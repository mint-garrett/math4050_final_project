"""
build_redcard_dataset.py
Garrett Vieira MATH4050

Builds redCard_model.csv from Matches.csv for a decision tree that explains
how likely a red card is in a match.

"""
import numpy
import pandas

#clean some extreme outliers in data
MAX_FOULS = 50
MAX_TEAM_REDS = 3    

matches = pandas.read_csv("Matches.csv", low_memory=False, parse_dates=["MatchDate"])
matches["match_id"] = matches.index              #trace rows back to Matches.csv
n0 = len(matches)

# ---------------------------------------------------------------- choose rows
needed = ["HomeFouls", "AwayFouls", "HomeYellow", "AwayYellow", "HTHome", "HTAway",
          "HomeRed", "AwayRed", "OddHome", "OddDraw", "OddAway"]
df = matches.dropna(subset=needed)
n1 = len(df)
df = df[(df.OddHome > 1.0) & (df.OddDraw > 1.0) & (df.OddAway > 1.0)]      # removes odds <0
n2 = len(df)
df = df[(df.HomeFouls > 0) & (df.AwayFouls > 0)]                           # ensures fouls have happened in a match
df = df[(df.HomeFouls <= MAX_FOULS) & (df.AwayFouls <= MAX_FOULS)]
df = df[(df.HomeRed <= MAX_TEAM_REDS) & (df.AwayRed <= MAX_TEAM_REDS)].copy()
n3 = len(df)

#response variable
df["any_red"] = (df.TotalRed > 0).astype(int)

# total fouls and yellow 
df["TotalFouls"] = df.HomeFouls + df.AwayFouls
df["TotalYellows"] = df.HomeYellow + df.AwayYellow

# Odds -> probabilities, then remove the bookmaker margin (normalize to sum to 1).
# P_Draw is omitted because P_Home + P_Draw + P_Away = 1 (it would be redundant).
inv = 1 / df[["OddHome", "OddDraw", "OddAway"]]
inv = inv.div(inv.sum(axis=1), axis=0)
df["P_Home"] = inv["OddHome"]
df["P_Away"] = inv["OddAway"]

##output variables
cols = ["match_id", "MatchDate", "Division", "HomeTeam", "AwayTeam",      # identifiers
        "HomeFouls", "AwayFouls", "TotalFouls",
        "HomeYellow", "AwayYellow", "TotalYellows",
        "HTHome", "HTAway",
        "P_Home", "P_Away",
        "any_red"]
out = df[cols]
out.to_csv("redCard_model.csv", index=False)