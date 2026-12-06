"""
build_goals_dataset.py
Garrett Vieira MATH4050

Builds goals_model.csv from Matches.csv.

Response variable : TotalGoals = FTHome + FTAway (full-time goals, both teams)
Features          : PRE-MATCH information only (Elo, form, bookmaker odds/lines,
                    and each team's rolling goals for/against from PRIOR matches).
                    Nothing from the match being predicted leaks into the features.

Usage:  python build_goals_model_linear_regression,py and build_goals_model_nn.py
"""
import numpy as np
import pandas as pd

SRC = "Matches.csv"
OUT = "goals_model.csv"
WINDOW = 10        # rolling window (matches) for goals for / against
MIN_PERIODS = 5    # need at least this many prior matches, else row is dropped

df = pd.read_csv(SRC, low_memory=False, parse_dates=["MatchDate"])
df["match_id"] = df.index                      # traceable back to Matches.csv rows
df = df.dropna(subset=["FTHome", "FTAway"])    # drop unplayed fixtures / missing scores
df = df.sort_values(["MatchDate", "match_id"]).reset_index(drop=True)

# ---------------------------------------------------------------- rolling goals
# Long format: one row per team per match, so a team's history includes both
# its home and away games. shift(1) excludes the current match (no leakage).
home = df[["match_id", "MatchDate", "HomeTeam", "FTHome", "FTAway"]].copy()
home.columns = ["match_id", "MatchDate", "Team", "GF", "GA"]
home["side"] = "Home"
away = df[["match_id", "MatchDate", "AwayTeam", "FTAway", "FTHome"]].copy()
away.columns = ["match_id", "MatchDate", "Team", "GF", "GA"]
away["side"] = "Away"
long = pd.concat([home, away]).sort_values(["Team", "MatchDate", "match_id"])

grp = long.groupby("Team")
for col in ["GF", "GA"]:
    long[f"{col}_roll"] = grp[col].transform(
        lambda s: s.shift(1).rolling(WINDOW, min_periods=MIN_PERIODS).mean()
    )

for side in ["Home", "Away"]:
    part = long[long.side == side][["match_id", "GF_roll", "GA_roll"]]
    part.columns = ["match_id", f"{side}_GF{WINDOW}", f"{side}_GA{WINDOW}"]
    df = df.merge(part, on="match_id", how="left")

# ---------------------------------------------------------------- odds features
# Keep rows with Elo, 1X2 odds and the over/under 2.5 line; drop invalid odds.
need = ["HomeElo", "AwayElo", "OddHome", "OddDraw", "OddAway", "Over25", "Under25"]
df = df.dropna(subset=need)
df = df[(df[["OddHome", "OddDraw", "OddAway", "Over25", "Under25"]] > 1.0).all(axis=1)]

# Convert odds to probabilities and remove the bookmaker margin (normalize to sum to 1)
inv = 1 / df[["OddHome", "OddDraw", "OddAway"]]
inv = inv.div(inv.sum(axis=1), axis=0)
df["P_Home"], df["P_Draw"], df["P_Away"] = inv["OddHome"], inv["OddDraw"], inv["OddAway"]
ov, un = 1 / df["Over25"], 1 / df["Under25"]
df["P_Over25"] = ov / (ov + un)

# ---------------------------------------------------------------- other features
df["EloDiff"] = df["HomeElo"] - df["AwayElo"]
df["EloAvg"] = (df["HomeElo"] + df["AwayElo"]) / 2
df["Month"] = df["MatchDate"].dt.month
df["TotalGoals"] = df["FTHome"] + df["FTAway"]

df = df.dropna(subset=[f"Home_GF{WINDOW}", f"Away_GF{WINDOW}",
                       f"Home_GA{WINDOW}", f"Away_GA{WINDOW}",
                       "Form3Home", "Form5Home", "Form3Away", "Form5Away"])

cols = [
    "match_id", "MatchDate", "Division", "HomeTeam", "AwayTeam",   # identifiers (drop before modeling)
    "HomeElo", "AwayElo", "EloDiff", "EloAvg",
    "Form3Home", "Form5Home", "Form3Away", "Form5Away",
    "P_Home", "P_Draw", "P_Away", "P_Over25",
    f"Home_GF{WINDOW}", f"Home_GA{WINDOW}", f"Away_GF{WINDOW}", f"Away_GA{WINDOW}",
    "Month",
    "TotalGoals",                                                  # response
]
out = df[cols].sort_values("MatchDate")
out.to_csv(OUT, index=False)
print(f"Wrote {OUT}: {out.shape[0]} rows x {out.shape[1]} columns")
print(f"Date range {out.MatchDate.min().date()} to {out.MatchDate.max().date()}")
print(out.TotalGoals.describe())