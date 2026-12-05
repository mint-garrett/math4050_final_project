import pandas
import numpy
import matplotlib
import pprint

#scan in Matches.csv
Matches = pandas.read_csv("Matches.csv")

col_list= ['Division', 'MatchDate', 'MatchTime', 'HomeTeam', 'AwayTeam', 'HomeElo', 'AwayElo', 'Form3Home', 'Form5Home', 'Form3Away', 'Form5Away', 'FTHome', 'FTAway', 'FTResult', 'HTHome', 'HTAway', 'HTResult', 'HomeShots', 'AwayShots', 'HomeTarget', 'AwayTarget', 'HomeFouls', 'AwayFouls', 'HomeCorners', 'AwayCorners', 'HomeYellow', 'AwayYellow', 'HomeRed', 'AwayRed', 'OddHome', 'OddDraw', 'OddAway', 'MaxHome', 'MaxDraw', 'MaxAway', 'Over25', 'Under25', 'MaxOver25', 'MaxUnder25', 'HandiSize', 'HandiHome', 'HandiAway', 'C_LTH', 'C_LTA', 'C_VHD', 'C_VAD', 'C_HTB', 'C_PHB']
NAN_values_dict = {}

def count_nans():
    for col in range(48):
        key = col_list[col]
        NAN_values = Matches[key].apply(lambda x: pandas.isna(x) or x == '').sum()
        NAN_values_dict[key] = NAN_values
        print(f"{key}: {NAN_values}")

    return NAN_values_dict

output = count_nans()

sorted_dict = dict(sorted(output.items(), key=lambda item: item[1]))
pprint.pprint(sorted_dict, width = 40, sort_dicts=False)