"""
build_outcome_dataset.py
Author: <YOUR NAME(S)>   (Math 4050 Machine Learning Project, Fall 2026)

Builds outcome_model.csv from Matches.csv for a MULTINOMIAL LOGISTIC REGRESSION
that predicts the full-time result of a match (H = home win, D = draw, A = away win).

One row = one match.

Features (all known BEFORE kickoff)
-----------------------------------
  HomeElo, AwayElo           Elo ratings of the two teams
  Form3Home/Away, Form5Home/Away
                             points earned in each team's previous 3 / 5 matches
                             (verified against Matches.csv: these exclude the current match)
  EloDiff, Form3Diff, Form5Diff   home minus away (compact "gap" versions of the above)

Design choices
--------------
* Bookmaker odds are deliberately left out. They already encode a professional forecast of the
  result, so they would swamp the Elo and form effects you want to interpret. (They make a good
  external benchmark to mention in the report.)
* Cold start: form is a sum over a team's last 3 / 5 matches, so it is only comparable once BOTH
  teams have at least 5 earlier matches in the data. Earlier rows are dropped. (This replaces the
  old "all four form values equal 0" rule, which also removed genuine rows where both teams had
  really earned 0 points and still kept rows where only one team had no history.)
* Collinearity: EloDiff = HomeElo - AwayElo and Form*Diff = Home - Away are exact linear
  combinations of the raw columns. In a logistic regression with p-values, use EITHER the raw
  pair OR the Diff version of each feature, not both.
* Identifiers (not features): match_id, MatchDate, Division, HomeTeam, AwayTeam.
"""
import pandas

MIN_PRIOR_MATCHES = 5      # both teams need this many earlier matches (matches the Form5 window)

matches = pandas.read_csv("Matches.csv", low_memory=False, parse_dates=["MatchDate"])
matches["match_id"] = matches.index                     # lets you trace rows back to Matches.csv
matches = matches.dropna(subset=["FTResult"])           # drop unplayed fixtures
matches = matches.sort_values(["MatchDate", "match_id"]).reset_index(drop=True)

# ---------------------------------------------------------------- history length per team
# Count how many matches each team played BEFORE this one (home and away games together).
home = matches[["match_id", "MatchDate", "HomeTeam"]].rename(columns={"HomeTeam": "Team"})
home["side"] = "Home"
away = matches[["match_id", "MatchDate", "AwayTeam"]].rename(columns={"AwayTeam": "Team"})
away["side"] = "Away"
long = pandas.concat([home, away]).sort_values(["Team", "MatchDate", "match_id"])
long["prior_matches"] = long.groupby("Team").cumcount()
for side in ["Home", "Away"]:
    part = long[long.side == side][["match_id", "prior_matches"]]
    part.columns = ["match_id", side + "_prior"]
    matches = matches.merge(part, on="match_id", how="left")

# ---------------------------------------------------------------- choose rows
needed = ["HomeElo", "AwayElo", "Form3Home", "Form5Home", "Form3Away", "Form5Away"]
df = matches.dropna(subset=needed)
df = df[(df.Home_prior >= MIN_PRIOR_MATCHES) & (df.Away_prior >= MIN_PRIOR_MATCHES)].copy()

# ---------------------------------------------------------------- features
df["EloDiff"] = df.HomeElo - df.AwayElo
df["Form3Diff"] = df.Form3Home - df.Form3Away
df["Form5Diff"] = df.Form5Home - df.Form5Away

# ---------------------------------------------------------------- output
cols = ["match_id", "MatchDate", "Division", "HomeTeam", "AwayTeam",      # identifiers (not features)
        "HomeElo", "AwayElo", "EloDiff",
        "Form3Home", "Form5Home", "Form3Away", "Form5Away", "Form3Diff", "Form5Diff",
        "FTResult"]                                                         # response
out = df[cols]
out.to_csv("outcome_model.csv", index=False)

print(f"Wrote outcome_model.csv: {out.shape[0]} rows x {out.shape[1]} cols, "
      f"{out.Division.nunique()} divisions, {out.MatchDate.min().date()} to {out.MatchDate.max().date()}")
print(out.FTResult.value_counts(normalize=True).round(3).to_string())