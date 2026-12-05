"""
build_comeback_dataset.py
Garrett Vieira MATH4050

Builds comeback_model.csv from Matches.csv for a random forest that predicts
whether a team that is LOSING AT HALF TIME comes back.

One row = one match that was not tied at half time. "Trailing" is the team
behind at half time, "leading" is the team ahead.

Dataset design choices:
--------------
* Halftime draws are excluded on purpose: with no trailing team, "comeback" is undefined.

* Feature Identification variables (5): 
    "match_id", "MatchDate", "Division", "trailing_team", "leading_team"

* Features (16): 
    "home_is_trailing", "half_time_margin", "trailing_elo", "leading_elo", "elo_diff","trailing_odds", "leading_odds", "draw_odds",
    "trailing_form3", "trailing_form5", "leading_form3", "leading_form5", "trailing_GF10", "trailing_GA10", "leading_GF10", "leading_GA10",

* The response variable `comeback` is defined as the trailing team wins or draws at full time

* Leakage: FTResult / HTResult are NOT written to the output, and the raw
  home/away columns (odds, Elo, form) are replaced by trailing/leading versions.

* Team names, division, form and rolling goals history are added as features.
  Rolling history uses PRIOR matches only (shift(1)), so nothing from the match
  itself leaks in.

"""
import numpy
import pandas

COMEBACK_DEFINITION = "draw_or_better"
WINDOW, MIN_PERIODS = 10, 5                                                           #rolling goals window (matches) and minimum history

#initial setup
matches = pandas.read_csv("Matches.csv", low_memory=False, parse_dates=["MatchDate"]) #reads in original matches.csv
matches["match_id"] = matches.index                                                   #lets you trace rows back to Matches.csv order
matches = matches.dropna(subset=["FTHome", "FTAway"])                                 #drop unplayed fixtures
matches = matches.sort_values(["MatchDate", "match_id"]).reset_index(drop=True)       #sorts by date first, and then to original matches.csv index

#feature engineering 
home = matches[["match_id", "MatchDate", "HomeTeam", "FTHome", "FTAway"]].copy()      #creates copy of old matches df columns for home team data augmentation
home.columns = ["match_id", "MatchDate", "Team", "GF", "GA"]                          #renames above augmented columns
home["side"] = "Home"                                                                 #creates new column to label all new home data
away = matches[["match_id", "MatchDate", "AwayTeam", "FTAway", "FTHome"]].copy()      #creates copy of old matches df columns for away team data augmentation
away.columns = ["match_id", "MatchDate", "Team", "GF", "GA"]                          #renames above augmented columns
away["side"] = "Away"                                                                 #creates new column to label all new away data
long = pandas.concat([home, away]).sort_values(["Team", "MatchDate", "match_id"])     #combines both new dfs and sorts by specified variables
for col in ["GF", "GA"]:
    long[col + "_roll"] = long.groupby("Team")[col].transform(                        #creates a new column for rolling historical goal values for a team
        lambda s: s.shift(1).rolling(WINDOW, min_periods=MIN_PERIODS).mean())         #moves values forward by one row, & computes rolling averages from WINDOW previous matches and no less than MIN_PERIODS
for side in ["Home", "Away"]:
    part = long[long.side == side][["match_id", "GF_roll", "GA_roll"]]                #matches match id, gf/ga roll with home/away side
    part.columns = ["match_id", side + "_GF", side + "_GA"]                           #renames gf/ga to h/a_gf/ga
    matches = matches.merge(part, on="match_id", how="left")                          #merges matches df with part df

#mid stage df creation
needed = ["Division", "HomeTeam", "AwayTeam", "HTHome", "HTAway", "HTResult", "FTResult",
          "OddHome", "OddDraw", "OddAway", "HomeElo", "AwayElo",
          "Form3Home", "Form5Home", "Form3Away", "Form5Away",                         #creates subset of matches df columns to be used as features 
          "Home_GF", "Home_GA", "Away_GF", "Away_GA"]
df = matches.dropna(subset=needed)                                                    #creates new df with features as columns
df = df[(df.OddHome > 1.0) & (df.OddDraw > 1.0) & (df.OddAway > 1.0)]                 #removes invalid (0) odds
df = df[df.HTResult != "D"].copy()                                                    #filters rows where HTresult isn't D, and that is the new working copy

#series creation that aids in final df augmentation
ht = df.HTResult == "A"                                                               #creates series with True values where the away team is winning at half, and vice versa
df["home_is_trailing"] = ht.astype(int)                                               #creates new column where the away team is winning at half and assigns and integer values
df["half_time_margin"] = (df.HTHome - df.HTAway).abs()                                #new column that finds absolute difference of the score at half time

def pick(home_col, away_col, trailing):
    #Value for the trailing team (trailing=True) or the leading team (trailing=False).
    if trailing:
        return numpy.where(ht, df[home_col], df[away_col])                            #defines sorting function to use ht series as conditional to say = 
    else:                                                                             #if true, put fill column with this value, if false, fill column with this value
        return numpy.where(ht, df[away_col], df[home_col])

#many statments that are filled based on pick function and ht series
df["trailing_team"] = pick("HomeTeam", "AwayTeam", True)                              #trailing team = which team is trailing
df["leading_team"] = pick("HomeTeam", "AwayTeam", False)                              #leading team = which team is winning
df["trailing_elo"] = pick("HomeElo", "AwayElo", True)                                 #elo value of trailing team
df["leading_elo"] = pick("HomeElo", "AwayElo", False)                                 #elo of winning team
df["elo_diff"] = df.trailing_elo - df.leading_elo                                     #elo difference wrt trailing team
df["trailing_odds"] = pick("OddHome", "OddAway", True)                                #trailing team's odds of winning
df["leading_odds"] = pick("OddHome", "OddAway", False)                                #leading team's odds of winning
df["draw_odds"] = df.OddDraw                                                          #odds of a draw
df["trailing_form3"] = pick("Form3Home", "Form3Away", True)                           #trailing team's last 3 match outcomes
df["trailing_form5"] = pick("Form5Home", "Form5Away", True)                           #trailing team's last 5 matche outcomes
df["leading_form3"] = pick("Form3Home", "Form3Away", False)                           #leading team's last 3 match outcomes
df["leading_form5"] = pick("Form5Home", "Form5Away", False)                           #leading team's last 5 matche outcomes
df["trailing_GF10"] = pick("Home_GF", "Away_GF", True)                                #total goals trailing team has scored in last 10 matches
df["trailing_GA10"] = pick("Home_GA", "Away_GA", True)                                #total goals trailing team has conceded in last 10 matches
df["leading_GF10"] = pick("Home_GF", "Away_GF", False)                                #total goals home team has scored in the last 10 matches
df["leading_GA10"] = pick("Home_GA", "Away_GA", False)                                #total goals home team has conceded in last 10 matches

#reaugments ht series to fill with home and away categories
trail_letter = numpy.where(ht, "H", "A")                                              #assigns h to where ht is true, so if home team is losing, put h here
lead_letter = numpy.where(ht, "A", "H")                                               #opposite of above line

df["comeback"] = (df.FTResult != lead_letter).astype(int)                             #creates new column that assigns 1 if halftime leader did not win

#sets up FINAL df columns to be exported to the csv
cols = ["match_id", "MatchDate", "Division", "trailing_team", "leading_team",   # identifiers 
        "home_is_trailing", "half_time_margin",
        "trailing_elo", "leading_elo", "elo_diff",
        "trailing_odds", "leading_odds", "draw_odds",
        "trailing_form3", "trailing_form5", "leading_form3", "leading_form5",
        "trailing_GF10", "trailing_GA10", "leading_GF10", "leading_GA10",
        "comeback"]
out = df[cols]                                                                       #creates final df to be exported.
out.to_csv("comeback_model.csv", index=False)
print(f"{COMEBACK_DEFINITION}: wrote comeback_model.csv  {out.shape[0]} rows x {out.shape[1]} cols, "
      f"comeback rate {out.comeback.mean():.3f}")