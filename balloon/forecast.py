import datetime as dt
import io
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from balloon.log import LOG_TIMEZONE, parse_log, tail_lines
from balloon.rotation import ROTATION_COLUMNS, ROTATION_LOG_PATH, short_run_servers
from balloon.servers import merge_relay_addresses, relay_targets
from balloon.voters import (SNAPSHOT_LOG_PATH, SNAPSHOT_STALE_MINUTES, read_changes, read_snapshots,
                            recent_snapshots, voters_waiting)

# "Will a lobby form?" model: chance some server hits `threshold`+ players (FORECAST_PLAYERS) within the next hour.
# The daily report trains it on the whole log and saves it; the 5-minute poller (main.py) loads it and
# scores the latest check, so features can look back at recent checks. Both build features with
# check_frame + feature_matrix, so training and live scoring always see the same inputs.
FORECAST_MINUTES = 60
# Servers that were the busiest most often get their own feature; the rest share one "other server" bucket.
# Off: the servers that mattered in October don't now, and dropping them helped the rolling test (2026-12-15 audit)
FORECAST_SERVERS = 0
FORECAST_MIN_SERVER_CHECKS = 20
# A feature that only a day or two of the log can teach just memorizes those days, so day of week and
# holidays are left out until there's enough of each: until then it's weekend vs weekday, and no holiday flag
FORECAST_MIN_DATES_PER_WEEKDAY = 2
FORECAST_MIN_HOLIDAY_DATES = 3
# Momentum: how much the busiest server's count changed over these lookbacks
MOMENTUM_MINUTES = (15, 30)
# "Minutes since the last lobby" stops counting here
SINCE_BUSY_CAP_MINUTES = 24 * 60
# Live scoring reads this much of the end of the log, enough to cover the longest lookback
TAIL_BYTES = 2_000_000
# Voters waiting: the most Balloon Race voters (balloon/voters.py) on one rotating server that isn't on
# Balloon Race yet. Left out until the tracker's snapshots cover this many days and this many checks had voters
# waiting: with 10 days and 38 such checks it made the rolling test slightly worse.
FORECAST_MIN_VOTER_DATES = 14
FORECAST_MIN_VOTER_CHECKS = 25
# Players on rotating servers: humans on all the rotating servers the tracker watches (rotation_tracker.py), whatever
# map they're on. On 2026-11-07 it was the only one of 15 candidate inputs that helped the rolling test on most days
# (model_test/test_features.py). Each server's latest reading counts for this long; left out until the tracker's
# log covers this many days.
ROTATION_STALE_MINUTES = 10
FORECAST_MIN_ROTATION_DATES = 14
# Live scoring reads this much of the end of the rotation log, many hours of every server
ROTATION_TAIL_BYTES = 200_000
# Rolling evaluation: every day after the first EVAL_MIN_TRAIN_DAYS is predicted by a model trained only on the
# days before it. With short-run servers left out, lobbies are rare (17 in 46 days on 2026-11-30), so testing only
# the latest 14 days left as few as one lobby to score against; every day is tested instead.
EVAL_MIN_TRAIN_DAYS = 7
CALIBRATION_BINS = np.linspace(0, 1, 11)
# Training weights halve every this many days back from the newest check, so the model follows how busy Balloon
# Race is now rather than averaging in a busier past. On 2026-12-15 lobbies were dying off and the unweighted model
# overpredicted; this was the biggest gain in the audit, on both the next hour and the hourly outlook.
RECENCY_HALF_LIFE_DAYS = 21
# The website's hourly strip: how many hours ahead (after "Now") the live status scores
HOURLY_HOURS = 24


# Address of the busiest server at each check. Older checks were logged before per-server lines
# existed, so their address is guessed from the server's name.
def busiest_addrs(df, server_df):
    top = server_df.sort_values('players').groupby('ts').last()['addr']
    by_name = server_df.groupby('name')['addr'].agg(lambda a: a.mode().iloc[0])
    return df['ts'].map(top).fillna(df['server_name'].map(by_name))


# Most voters waiting on any one server at each check, and whether the tracker was running yet then
def add_voters(f, voter_rows):
    f['voters_waiting'], f['has_voter_data'] = 0.0, 0.0
    if not voter_rows:
        return
    v = pd.DataFrame(voter_rows)
    v['ts'] = pd.to_datetime(v['ts']).dt.tz_localize('UTC').dt.tz_convert(f['ts'].dt.tz).astype(f['ts'].dtype)
    v = v.sort_values('ts')
    tolerance = pd.Timedelta(minutes=SNAPSHOT_STALE_MINUTES)
    for _, rows in v.groupby('addr'):
        on = pd.merge_asof(f[['ts']], rows[['ts', 'voters']], on='ts', direction='backward', tolerance=tolerance)
        f['voters_waiting'] = np.maximum(f['voters_waiting'], on['voters'].fillna(0).to_numpy())
    f['has_voter_data'] = (f['ts'] >= v['ts'].iloc[0]).astype(float)


# The tracker's rotation log as rows of (ts in UTC, addr, humans); `tail_bytes` reads just the end of it.
# Short-run servers are left out.
def read_rotation(path=ROTATION_LOG_PATH, tail_bytes=None):
    try:
        if tail_bytes:
            text = '\n'.join(tail_lines(path, tail_bytes))
        else:
            with open(path, encoding='utf-8', errors='replace') as f:
                text = f.read()
    except FileNotFoundError:
        return pd.DataFrame(columns=['ts', 'addr', 'humans'])
    r = pd.read_csv(io.StringIO(text), names=ROTATION_COLUMNS, header=None, usecols=['ts', 'addr', 'players', 'bots'])
    r = r[(r['ts'] != 'ts') & ~r['addr'].isin(short_run_servers())]
    r['ts'] = pd.to_datetime(r['ts'], errors='coerce').dt.tz_localize('UTC')
    # Offline servers are logged with 0 players
    players, bots = (pd.to_numeric(r[c], errors='coerce').fillna(0) for c in ('players', 'bots'))
    r['humans'] = (players - bots).clip(lower=0)
    return r.dropna(subset=['ts'])[['ts', 'addr', 'humans']]


# Humans on all the watched rotating servers at each check, and whether the tracker had any of them then
def add_rotation(f, rotation_rows):
    f['rotation_players'], f['has_rotation_data'] = 0.0, 0.0
    if rotation_rows is None or rotation_rows.empty:
        return
    r = rotation_rows.copy()
    r['ts'] = r['ts'].dt.tz_convert(f['ts'].dt.tz).astype(f['ts'].dtype)
    r = r.sort_values('ts')
    tolerance, seen = pd.Timedelta(minutes=ROTATION_STALE_MINUTES), np.zeros(len(f), dtype=bool)
    for _, rows in r.groupby('addr'):
        on = pd.merge_asof(f[['ts']], rows[['ts', 'humans']], on='ts', direction='backward', tolerance=tolerance)
        f['rotation_players'] += on['humans'].fillna(0).to_numpy()
        seen |= on['humans'].notna().to_numpy()
    f['has_rotation_data'] = seen.astype(float)


# One row per check with everything the features need, each computed only from that check and earlier ones
def check_frame(df, server_df, threshold, check_minutes, voter_rows=None, rotation_rows=None):
    f = df.sort_values('ts').reset_index(drop=True)
    f['addr'] = busiest_addrs(f, server_df)
    per_check = server_df.groupby('ts')['players'].agg(['sum', 'size'])
    # Older checks only know the busiest server
    f['total_players'] = f['ts'].map(per_check['sum']).fillna(f['online_players'])
    f['servers_on'] = f['ts'].map(per_check['size']).fillna((f['online_players'] > 0).astype(int))
    history = f[['ts', 'online_players']].rename(columns={'ts': 'then', 'online_players': 'players_then'})
    tolerance = pd.Timedelta(minutes=check_minutes)
    for minutes in MOMENTUM_MINUTES:
        then = pd.merge_asof(pd.DataFrame({'then': f['ts'] - pd.Timedelta(minutes=minutes)}), history,
                             on='then', direction='backward', tolerance=tolerance)
        # No check back then (start of the log, or the tracker was down): count it as no change
        f[f'change_{minutes}'] = f['online_players'] - then['players_then'].fillna(f['online_players']).values
    busy = f.loc[f['online_players'] >= threshold, ['ts']].rename(columns={'ts': 'last_busy'})
    last = pd.merge_asof(f[['ts']], busy, left_on='ts', right_on='last_busy', direction='backward')
    since = (f['ts'] - last['last_busy']).dt.total_seconds() / 60
    f['minutes_since_busy'] = since.fillna(SINCE_BUSY_CAP_MINUTES).clip(upper=SINCE_BUSY_CAP_MINUTES)
    add_voters(f, voter_rows)
    add_rotation(f, rotation_rows)
    return f


def feature_matrix(f, cfg):
    players = f['online_players'].to_numpy(dtype=float)
    hour = (f['ts'].dt.hour + f['ts'].dt.minute / 60).to_numpy(dtype=float)
    angle = 2 * np.pi * hour / 24
    day = f['ts'].dt.dayofweek.to_numpy()
    days = [(day == d).astype(float) for d in range(7)] if cfg['use_days'] else [(day >= 5).astype(float)]
    # Nobody on means no busiest server, so it falls in the "other" bucket (all zeros)
    addr, on = f['addr'].to_numpy(dtype=object), players > 0
    servers = [((addr == s) & on).astype(float) for s in cfg['servers']]
    holidays = [f['ts'].dt.date.isin(cfg['holiday_dates']).to_numpy(dtype=float)] if cfg['use_holidays'] else []
    # Checks from before the tracker started have no count, so the flag keeps them from reading as "0 voters on".
    # Models saved before this feature existed have no use_voters.
    voters = ([f['has_voter_data'].to_numpy(dtype=float), f['voters_waiting'].to_numpy(dtype=float)]
              if cfg.get('use_voters') else [])
    # Same flag for checks from before the rotation tracker started
    rotation = ([f['has_rotation_data'].to_numpy(dtype=float), np.log1p(f['rotation_players'].to_numpy(dtype=float))]
                if cfg.get('use_rotation') else [])
    return np.column_stack([
        np.log1p(players), (players >= cfg['threshold']).astype(float),
        np.log1p(f['total_players'].to_numpy(dtype=float)), f['servers_on'].to_numpy(dtype=float),
        *[f[f'change_{m}'].to_numpy(dtype=float) for m in MOMENTUM_MINUTES],
        np.log1p(f['minutes_since_busy'].to_numpy(dtype=float)),
        np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle),
        *days, *servers, *holidays, *voters, *rotation,
    ])


# What each column of feature_matrix means, as (label, columns). Inputs spread over several columns (time of
# day, day of week) are one entry, so they can be ranked as a whole
def feature_groups(cfg, server_names=None):
    names = server_names or {}
    return [
        ('Players on the busiest server', 1), ('A lobby is already up', 1), ('Players on all servers', 1),
        ('Servers with anyone on', 1),
        *[(f'Change on the busiest server, last {m} min', 1) for m in MOMENTUM_MINUTES],
        ('Time since the last lobby', 1), ('Time of day', 4),
        ('Day of the week', 7) if cfg['use_days'] else ('Weekend', 1),
        *[(f"Busiest server is {names.get(s, s)}", 1) for s in cfg['servers']],
        *([('Holiday', 1)] if cfg['use_holidays'] else []),
        *([('Balloon Race voters waiting', 2)] if cfg.get('use_voters') else []),
        *([('Players on rotating servers', 2)] if cfg.get('use_rotation') else []),
    ]


# The model's strongest inputs. Features are standardized, so a weight is the change in log-odds of a lobby
# for one standard deviation of that input; a multi-column input gets the length of its weights and no direction
def top_features(model, cfg, server_names=None, count=6):
    coefs = model[-1].coef_[0]
    out, col = [], 0
    for label, width in feature_groups(cfg, server_names):
        w = coefs[col:col + width]
        col += width
        out.append({'name': label, 'weight': round(float(np.sqrt((w ** 2).sum())), 3),
                    'direction': None if width > 1 else ('up' if w[0] > 0 else 'down')})
    return sorted(out, key=lambda f: f['weight'], reverse=True)[:count]


# 1 if a later check within the next hour is busy; checks whose next hour is mostly missing (end of the
# log, or the tracker was down) are dropped
def lobby_labels(f, threshold, check_minutes):
    ts, busy = f['ts'].values, (f['online_players'] >= threshold).values
    horizon = np.timedelta64(FORECAST_MINUTES, 'm')
    labels, keep = [], []
    for i in range(len(f)):
        end = np.searchsorted(ts, ts[i] + horizon, side='right')
        if end - i - 1 < FORECAST_MINUTES // check_minutes * 0.75:
            continue
        labels.append(busy[i + 1:end].any())
        keep.append(i)
    return np.array(keep, dtype=int), np.array(labels, dtype=int)


def pick_servers(addrs, players):
    counts = addrs[players > 0].value_counts()
    return counts[counts >= FORECAST_MIN_SERVER_CHECKS].index[:FORECAST_SERVERS].tolist()


# Strong regularization: with only a handful of lobbies to learn from, weaker settings were overconfident and
# scored worse than guessing the base rate on checks without a lobby yet. C=0.003 beat 0.01 on 2026-12-15 (66 days);
# tree models (gradient boosting, random forest) still lost to it.
def new_forecast_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.003, max_iter=2000))


# Fit the forecast model with recent checks weighted more (RECENCY_HALF_LIFE_DAYS), averaging 1 per check
def fit_forecast_model(ts, X, y):
    age_days = ((ts.max() - ts).dt.total_seconds() / 86400).to_numpy()
    w = 0.5 ** (age_days / RECENCY_HALF_LIFE_DAYS)
    return new_forecast_model().fit(X, y, logisticregression__sample_weight=w * len(w) / w.sum())


def scores(y, probs, guess):
    out = {'examples': int(len(y)), 'positives': int(y.sum()),
           # Neighboring checks share most of their next hour, so separate lobbies are the real sample size
           'lobbies': int(((y == 1) & (np.r_[0, y[:-1]] == 0)).sum())}
    if not len(y):
        return out
    out.update(log_loss=round(log_loss(y, probs, labels=[0, 1]), 4),
               baseline_log_loss=round(log_loss(y, guess, labels=[0, 1]), 4),
               brier=round(float(brier_score_loss(y, probs)), 4),
               baseline_brier=round(float(brier_score_loss(y, guess)), 4),
               base_rate=round(float(y.mean()), 4))
    # The headline: how much better than always guessing the average, in log loss (0 = no better, below 0 = worse)
    if out['baseline_log_loss']:
        out['skill'] = round(1 - out['log_loss'] / out['baseline_log_loss'], 4)
    # AUC needs both outcomes. With lobbies this rare, AUC looks good easily; PR-AUC (average precision) is
    # how well the checks before a lobby are picked out, and guessing scores about base_rate on it
    if len(set(y)) == 2:
        auc = float(roc_auc_score(y, probs))
        out.update(auc=round(auc, 3), gini=round(2 * auc - 1, 3),
                   pr_auc=round(float(average_precision_score(y, probs)), 4))
    return out


def calibration(y, probs):
    bins = np.clip(np.digitize(probs, CALIBRATION_BINS[1:-1]), 0, len(CALIBRATION_BINS) - 2)
    return [{'from': round(CALIBRATION_BINS[b], 1), 'to': round(CALIBRATION_BINS[b + 1], 1), 'checks': int((bins == b).sum()),
             'predicted': round(float(probs[bins == b].mean()), 3), 'actual': round(float(y[bins == b].mean()), 3)}
            for b in range(len(CALIBRATION_BINS) - 1) if (bins == b).any()]


# Rolling-origin test: each test day is predicted by a model fit only on examples whose next hour ended
# before that day started, so no test lobby leaks into training. Scored on every check, and on just the
# checks without a lobby yet (the question that matters; checks already busy are easy).
def rolling_evaluation(ts, X, y, players, threshold):
    dates = ts.dt.date.to_numpy()
    test_days = sorted(set(dates))[EVAL_MIN_TRAIN_DAYS:]
    probs, guess, idx, used, fit_probs, fit_y = [], [], [], [], [], []
    for day in test_days:
        start = pd.Timestamp(day).tz_localize(ts.dt.tz)
        train = (ts < start - pd.Timedelta(minutes=FORECAST_MINUTES)).to_numpy()
        test = dates == day
        if train.sum() < 100 or len(set(y[train])) < 2 or not test.any():
            continue
        model = fit_forecast_model(ts[train], X[train], y[train])
        probs.append(model.predict_proba(X[test])[:, 1])
        # The same model scored on the data it was fit on; its gap to the test score is the overfitting
        fit_probs.append(model.predict_proba(X[train])[:, 1])
        fit_y.append(y[train])
        guess.append(np.full(test.sum(), y[train].mean()))
        idx.append(np.flatnonzero(test))
        used.append(day.isoformat())
    if not used:
        return None
    probs, guess, idx = np.concatenate(probs), np.concatenate(guess), np.concatenate(idx)
    test_y, is_open = y[idx], players[idx] < threshold
    fit_y = np.concatenate(fit_y)
    train_auc = round(float(roc_auc_score(fit_y, np.concatenate(fit_probs))), 3) if len(set(fit_y)) == 2 else None
    return {'method': 'rolling by day', 'test_days': used, 'all': scores(test_y, probs, guess), 'train_auc': train_auc,
            'no_lobby_yet': scores(test_y[is_open], probs[is_open], guess[is_open]),
            'calibration': calibration(test_y, probs)}


# Every check with its features, for training: (check frame, voter rows, relay targets, merged server_df)
def training_frame(df, server_df, threshold, check_minutes):
    voter_rows = voters_waiting(read_snapshots(), read_changes())
    # One relay server under several addresses counts as one server; the mapping is saved for live scoring
    targets = relay_targets(server_df)
    server_df = merge_relay_addresses(server_df, targets)
    f = check_frame(df, server_df, threshold, check_minutes, voter_rows, read_rotation())
    return f, voter_rows, targets, server_df


# Which inputs a model trained on the checks in `f` gets, and its training examples: (cfg, examples, X, y)
def forecast_examples(f, voter_rows, holiday_dates, threshold, check_minutes, timezone, targets):
    dates = f['ts'].dt.date.drop_duplicates()
    rotation_on = f['has_rotation_data'] > 0
    weekday_dates = pd.to_datetime(dates).dt.dayofweek.value_counts().reindex(range(7), fill_value=0)
    cfg = {'threshold': threshold, 'check_minutes': check_minutes, 'timezone': timezone,
           'servers': pick_servers(f['addr'], f['online_players']), 'relay_targets': targets,
           'use_days': bool(len(dates)) and bool(weekday_dates.min() >= FORECAST_MIN_DATES_PER_WEEKDAY),
           'use_holidays': bool(dates.isin(holiday_dates).sum() >= FORECAST_MIN_HOLIDAY_DATES),
           'holiday_dates': set(holiday_dates),
           'use_voters': len({r['ts'][:10] for r in voter_rows}) >= FORECAST_MIN_VOTER_DATES
                         and int((f['voters_waiting'] > 0).sum()) >= FORECAST_MIN_VOTER_CHECKS,
           'use_rotation': f.loc[rotation_on, 'ts'].dt.date.nunique() >= FORECAST_MIN_ROTATION_DATES,
           # The outlook can't know who'll be on later, so it assumes the usual count for each hour of the day
           'rotation_by_hour': [float(v) for v in f.loc[rotation_on].groupby(f['ts'].dt.hour)['rotation_players']
                                .median().reindex(range(24)).fillna(0)]}
    keep, y = lobby_labels(f, threshold, check_minutes)
    examples = f.iloc[keep].reset_index(drop=True)
    return cfg, examples, feature_matrix(examples, cfg), y


# Returns (info for the website, fit for the regression chart or None)
def train_lobby_forecast(df, server_df, holiday_dates, threshold, check_minutes, timezone, model_path):
    f, voter_rows, targets, server_df = training_frame(df, server_df, threshold, check_minutes)
    cfg, examples, X, y = forecast_examples(f, voter_rows, holiday_dates, threshold, check_minutes, timezone, targets)
    days = (f['ts'].max() - f['ts'].min()).days if len(f) else 0
    info = {'model': 'Logistic regression', 'recency_half_life_days': RECENCY_HALF_LIFE_DAYS, 'horizon_minutes': FORECAST_MINUTES, 'threshold': threshold, 'timezone': timezone,
            'days': days, 'examples': int(len(y)), 'positives': int(y.sum()), 'servers': cfg['servers'],
            'uses_day_of_week': cfg['use_days'], 'uses_holidays': cfg['use_holidays'], 'uses_voters': cfg['use_voters'],
            'uses_rotation': cfg['use_rotation']}
    if len(y) < 100 or y.sum() < 3 or y.sum() == len(y):
        print('Lobby forecast: not enough data to train')
        return dict(info, ready=False), None
    evaluation = rolling_evaluation(examples['ts'], X, y, examples['online_players'].to_numpy(), threshold)
    if evaluation:
        info['evaluation'] = evaluation
        a, o = evaluation['all'], evaluation['no_lobby_yet']
        print(f"Lobby forecast, {len(evaluation['test_days'])} test days, {o['lobbies']} lobbies: "
              f"no lobby yet {o.get('skill', 0):+.1%} vs guessing, PR-AUC {o.get('pr_auc')} "
              f"(guessing {o['base_rate']}), AUC {o.get('auc')}; all checks AUC {a.get('auc')}")
    model = fit_forecast_model(examples['ts'], X, y)
    info['top_features'] = top_features(model, cfg, server_df.groupby('addr')['name'].last().to_dict())
    trained = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    joblib.dump({'model': model, 'cfg': cfg, 'trained': trained}, model_path)
    # Each training check's score (log-odds of a lobby) and what happened, for the regression chart
    fit = {'score': model.decision_function(X), 'y': y}
    return dict(info, ready=True, trained=trained), fit


# The rolling test as the daily report would have scored it on each of `dates`, from only the checks logged
# before that date. For redrawing the forecast history after a change to the data or the test
# (generate_report.py --backfill-forecast-history). {date: (evaluation, days of data)}
def backfill_evaluations(df, server_df, holiday_dates, threshold, check_minutes, timezone, dates):
    f, voter_rows, targets, _ = training_frame(df, server_df, threshold, check_minutes)
    out = {}
    for date in dates:
        cutoff = pd.Timestamp(date).tz_localize(f['ts'].dt.tz)
        before = f[f['ts'] < cutoff].reset_index(drop=True)
        utc_cutoff = cutoff.tz_convert('UTC').strftime('%Y-%m-%d %H:%M:%S')
        voters = [r for r in voter_rows if r['ts'] < utc_cutoff]
        cfg, examples, X, y = forecast_examples(before, voters, holiday_dates, threshold, check_minutes, timezone,
                                                targets)
        if len(y) < 100 or y.sum() < 3 or y.sum() == len(y):
            continue
        evaluation = rolling_evaluation(examples['ts'], X, y, examples['online_players'].to_numpy(), threshold)
        if evaluation:
            out[date] = (evaluation, (before['ts'].max() - before['ts'].min()).days)
    return out


# Chance of a lobby in the next hour as of the latest check in the log, or None if there's no model yet
def predict_now(log_path, model_path, snapshot_path=SNAPSHOT_LOG_PATH):
    try:
        saved = joblib.load(model_path)
    except FileNotFoundError:
        return None
    cfg = saved['cfg']
    checks, servers = parse_log(tail_lines(log_path, TAIL_BYTES), exclude=short_run_servers())
    if checks.empty:
        return None
    for frame in (checks, servers):
        frame['ts'] = pd.to_datetime(frame['ts']).dt.tz_localize(LOG_TIMEZONE).dt.tz_convert(cfg['timezone'])
    voter_rows = None
    if cfg.get('use_voters'):
        voter_rows = voters_waiting(recent_snapshots(snapshot_path), read_changes())
    rotation_rows = read_rotation(tail_bytes=ROTATION_TAIL_BYTES) if cfg.get('use_rotation') else None
    # Models saved before relay merging have no relay_targets
    servers = merge_relay_addresses(servers, cfg.get('relay_targets', {}))
    f = check_frame(checks, servers, cfg['threshold'], cfg['check_minutes'], voter_rows, rotation_rows).tail(1)
    chance = float(saved['model'].predict_proba(feature_matrix(f, cfg))[0, 1])
    row = f.iloc[0]
    return {'chance': round(chance, 3), 'as_of': row['ts'].isoformat(), 'players': int(row['online_players']),
            'change_15': int(row['change_15']), 'voters_waiting': int(row['voters_waiting']),
            'rotation_players': int(row['rotation_players']), 'trained': saved['trained'],
            'hourly': hourly_outlook(saved['model'], cfg, row)}


# The daily outlook: the chance of a lobby within the hour starting at each of the next HOURLY_HOURS hours.
# Nobody can know who'll be on later, so each hour is scored as a quiet check (nobody on, no momentum, no voters
# waiting, the usual crowd for that hour on the rotating servers) that far after the last lobby, which leaves the
# time of day, day of week and holidays to drive it.
def hourly_outlook(model, cfg, row):
    start = row['ts'].floor('h') + pd.Timedelta(hours=1)
    hours = pd.date_range(start, periods=HOURLY_HOURS, freq='h')
    gone = (hours - row['ts']).total_seconds() / 60
    f = pd.DataFrame({'ts': hours, 'online_players': 0, 'addr': None, 'total_players': 0, 'servers_on': 0,
                      **{f'change_{m}': 0 for m in MOMENTUM_MINUTES},
                      'minutes_since_busy': np.minimum(row['minutes_since_busy'] + gone, SINCE_BUSY_CAP_MINUTES),
                      'voters_waiting': 0.0, 'has_voter_data': row['has_voter_data'],
                      # Models saved before this input have no rotation_by_hour
                      'rotation_players': [cfg.get('rotation_by_hour', [0.0] * 24)[t.hour] for t in hours],
                      'has_rotation_data': 1.0})
    chances = model.predict_proba(feature_matrix(f, cfg))[:, 1]
    return [{'ts': t.isoformat(), 'chance': round(float(c), 3)} for t, c in zip(hours, chances)]
