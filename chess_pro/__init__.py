"""Tomoe AI Championship Multi-Lineup 百鬼棋局 (Chess) Engine.

Strictly operates on tomoe1 (127.0.0.1:16384, MuMu VM 0) and never touches
tomoe2, frozen trace/live.py, models/current.json, or OAS source files.
"""

__version__ = "1.0.0"

AUTO_LINEUP = "auto"
BOT_PROFILE = "tomoe1"
BOT_MATCH_ACTION_LIMIT = 1000
MATCH_TIME_LIMIT_S = 2400
