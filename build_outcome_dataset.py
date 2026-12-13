"""
build_outcome_dataset.py
Garrett Vieira MATH4050

Builds outcome_model.csv from Matches.csv for a MULTINOMIAL LOGISTIC REGRESSION
that predicts the full-time result of a match (H = home win, D = draw, A = away win).

Features (all known BEFORE kickoff)
-----------------------------------
  HomeElo, AwayElo           Elo ratings of the two teams
  Form3Home/Away, Form5Home/Away
                             points earned in each team's previous 3 / 5 matches
                             (verified against Matches.csv: these exclude the current match)
  EloDiff, Form3Diff, Form5Diff   home minus away (compact "gap" versions of the above)

"""
import pandas

MIN_PRIOR_MATCHES = 5      # both teams need this many earlier matches (matches the Form5 window)

matches = pandas.read_csv("Matches.csv", low_memory=False, parse_dates=["MatchDate"])
matches["match_id"] = matches.index                     #trace rows back to Matches.csv
matches = matches.dropna(subset=["FTResult"])           # drop unplayed fixtures
matches = matches.sort_values(["MatchDate", "match_id"]).reset_index(drop=True)

# create separate df for home and away teams to find how many previous matchups there are between the two teams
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

# create dataframe with needed features, remove any rows without 5 prior matches
needed = ["HomeElo", "AwayElo", "Form3Home", "Form5Home", "Form3Away", "Form5Away"]
df = matches.dropna(subset=needed)
df = df[(df.Home_prior >= MIN_PRIOR_MATCHES) & (df.Away_prior >= MIN_PRIOR_MATCHES)].copy()

#compute EloDiff, Form3Diff and Form5 diff features
df["EloDiff"] = df.HomeElo - df.AwayElo
df["Form3Diff"] = df.Form3Home - df.Form3Away
df["Form5Diff"] = df.Form5Home - df.Form5Away

# final feature dataframe
cols = ["match_id", "MatchDate", "Division", "HomeTeam", "AwayTeam",      # identifiers
        "HomeElo", "AwayElo", "EloDiff",
        "Form3Home", "Form5Home", "Form3Away", "Form5Away", "Form3Diff", "Form5Diff",
        "FTResult"]                                                         # response
out = df[cols]
out.to_csv("outcome_model.csv", index=False)