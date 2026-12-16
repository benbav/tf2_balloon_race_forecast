# A server with at least this many human players is a "lobby". This one number drives everything: the Discord ping,
# the website's charts, top servers, alarm, countdown and forecast, the README table, and which rotating servers the
# rotation tracker watches. Change it here: the poller (main.py) uses it on its next check, the charts, forecast and
# website follow on the next daily report (generate_report.py), and the tracker after
# `sudo systemctl restart balloon-rotation`.
# 6 since 2026-12-16: 10+ lobbies got rare (15 in October, 5 in November, 1 by mid-December).
LOBBY_PLAYERS = 6
