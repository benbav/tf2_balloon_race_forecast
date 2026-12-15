# A server with at least this many human players is a "lobby": it pings Discord, sets off the website's alarm,
# picks which rotating servers the tracker watches, and is what the charts count.
# Change it here; the website reads it from site_data.json after the next daily report.
LOBBY_PLAYERS = 10
# The forecast predicts this many players instead. 10+ lobbies got rare (15 in October, 5 in November, 1 by
# 2026-12-15), so a 10+ forecast mostly said "about 1%"; 6+ has about half again as many to learn from and test on.
# The website reads it from the forecast's info in site_data.json.
FORECAST_PLAYERS = 6
