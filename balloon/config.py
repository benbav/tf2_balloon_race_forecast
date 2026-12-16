# A server with at least this many human players is a "lobby": it's what the website's charts, top servers, alarm,
# README table and lobby forecast all count. Change it here and everything follows: the charts and forecast on the
# next daily report (generate_report.py), the website from site_data.json after that.
# 6 since 2026-12-16: 10+ lobbies got rare (15 in October, 5 in November, 1 by mid-December).
LOBBY_PLAYERS = 6
# The Discord "lobby is up" ping goes off at this many players, and the rotation tracker watches the rotating
# servers that have had this many (restart balloon-rotation.service after changing it). Kept apart from
# LOBBY_PLAYERS so a lower website threshold doesn't flood Discord.
PING_PLAYERS = 10
