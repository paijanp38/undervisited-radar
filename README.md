# Undervisited Radar

Entry for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout"
bounty. `main.py` (Python 3.13, standard library only) reads one snapshot
from `/input/<id>.in` and writes its ranked picks to `/output/<id>.out`.

How it picks: it first estimates the week's kind from platform drift
(total daily visits, last day over first day) — a flat platform means no
breakouts, a surging one means many — which sets the expected breakout
count and the list length. It then ranks the eligible games
(visits < 25,000) with a worst-feature rank on quiet weeks, a logistic
model over trajectory features on normal weeks, and the average of the
two rankings on viral weeks, and keeps the number of picks that maximizes
the expected score under the competition's scoring rule. A zero-breakout
week is answered with an empty list. The output is fully deterministic.

Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next
Roblox Breakout" bounty, $500 in USDC.
