"""
build_redcard_dataset.py
Author: <YOUR NAME(S)>   (Math 4050 Machine Learning Project, Fall 2026)

Builds redCard_model.csv from Matches.csv for a decision tree that explains
how likely a red card is in a match.

One row = one match.

Responses
---------
  any_red    1 if at least one red card was shown (either team), else 0   -> classification
  TotalRed   number of red cards in the match (home + away)                -> optional count / regression

Features
--------
  Same-match, EXPLANATORY: fouls, yellows, halftime goals. These describe what the match looked like,
  so the tree explains red cards rather than forecasting them before kickoff
  (a second yellow is itself a red, so yellows are a strong, partly mechanical, predictor).
  Pre-match context: bookmaker-implied win probabilities (margin removed) and Division.

HomeRed / AwayRed are NOT written to the output: they sum to the response, so keeping
them as columns would leak the answer into the features.
"""
import numpy
import pandas

# Cleaning thresholds (documented so the report can justify them)
MAX_FOULS = 50       # drops a few clearly erroneous counts (raw max is 145)
MAX_TEAM_REDS = 3    # drops a handful of extreme rows (raw AwayRed max is 9)

matches = pandas.read_csv("Matches.csv", low_memory=False, parse_dates=["MatchDate"])
matches["match_id"] = matches.index              # lets you trace rows back to Matches.csv
n0 = len(matches)

# ---------------------------------------------------------------- choose rows
needed = ["HomeFouls", "AwayFouls", "HomeYellow", "AwayYellow", "HTHome", "HTAway",
          "HomeRed", "AwayRed", "OddHome", "OddDraw", "OddAway"]
df = matches.dropna(subset=needed)
n1 = len(df)
df = df[(df.OddHome > 1.0) & (df.OddDraw > 1.0) & (df.OddAway > 1.0)]      # removes invalid (0) odds
n2 = len(df)
df = df[(df.HomeFouls > 0) & (df.AwayFouls > 0)]                           # 0 fouls = missing data, not real
df = df[(df.HomeFouls <= MAX_FOULS) & (df.AwayFouls <= MAX_FOULS)]
df = df[(df.HomeRed <= MAX_TEAM_REDS) & (df.AwayRed <= MAX_TEAM_REDS)].copy()
n3 = len(df)

# ---------------------------------------------------------------- responses
df["TotalRed"] = df.HomeRed + df.AwayRed
df["any_red"] = (df.TotalRed > 0).astype(int)

# ---------------------------------------------------------------- features
df["TotalFouls"] = df.HomeFouls + df.AwayFouls
df["TotalYellows"] = df.HomeYellow + df.AwayYellow

# Odds -> probabilities, then remove the bookmaker margin (normalize to sum to 1).
# P_Draw is omitted because P_Home + P_Draw + P_Away = 1 (it would be redundant).
inv = 1 / df[["OddHome", "OddDraw", "OddAway"]]
inv = inv.div(inv.sum(axis=1), axis=0)
df["P_Home"] = inv["OddHome"]
df["P_Away"] = inv["OddAway"]

# ---------------------------------------------------------------- output (no HomeRed / AwayRed / raw odds)
cols = ["match_id", "MatchDate", "Division", "HomeTeam", "AwayTeam",      # identifiers (not features)
        "HomeFouls", "AwayFouls", "TotalFouls",
        "HomeYellow", "AwayYellow", "TotalYellows",
        "HTHome", "HTAway",
        "P_Home", "P_Away",
        "TotalRed", "any_red"]
out = df[cols]
out.to_csv("redCard_model.csv", index=False)

print(f"Rows: {n0} in Matches.csv -> {n1} with card/foul/odds data -> {n2} valid odds -> {n3} after outlier filters")
print(f"Wrote redCard_model.csv: {out.shape[0]} rows x {out.shape[1]} cols")
print(f"any_red rate: {out.any_red.mean():.3f}")
print(out.TotalRed.value_counts().sort_index().to_string())