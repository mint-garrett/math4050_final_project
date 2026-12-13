"""
build_redCard_model.py
Garrett Vieira MATH4050

Builds a regression decision tree that predicts how likely a red card is to be awarded in a match,
given some paramaters.

Features:
        "HomeFouls", "AwayFouls", "TotalFouls",
        "HomeYellow", "AwayYellow", "TotalYellows",
        "HTHome", "HTAway",
        "P_Home", "P_Away",
        "any_red"] <<--response
"""
import pandas
import matplotlib.pyplot

from sklearn.dummy import DummyRegressor
from sklearn.metrics import (mean_squared_error,
                             r2_score,
                             roc_auc_score)
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.model_selection import cross_val_predict, GridSearchCV, train_test_split

#initial setup
RANDOM_STATE = 15 #"standardize" randomness
whole_redCard_dataset = pandas.read_csv("redCard_model.csv")         #scan in redCard_model.csv as pandas df
X_redCard = whole_redCard_dataset.drop(columns= ["match_id", "MatchDate", "Division", 
                                                 "HomeTeam", "AwayTeam", "any_red", "TotalRed"]) #drop response and identifiers
y_redCard = whole_redCard_dataset["any_red"]
features  = list(X_redCard.columns)   

#test train split
(X_train, 
X_test, 
y_train, 
y_test) = train_test_split(
    X_redCard, 
    y_redCard, 
    test_size= .3, 
    random_state=RANDOM_STATE)

#make null model
null_model = DummyRegressor(strategy="mean")
null_model.fit(X_train, y_train) 
null_pred_test = null_model.predict(X_test)
null_pred_train = null_model.predict(X_train)

#null model metrics
print("---begin null model metrics---\n")
print("red card rate in dataset:", y_train.mean())
print("null train Mse:  ", mean_squared_error(y_train, null_pred_train))
print("null test Mse:  ", mean_squared_error(y_test, null_pred_test))
print("null train r^2:", r2_score(y_train, null_pred_train))
print("null test r^2:", r2_score(y_test, null_pred_test))
print("null train roc auc:", roc_auc_score(y_train, null_pred_train))
print(" null test roc auc:", roc_auc_score(y_test, null_pred_test))
print("---end null model metrics---\n")

#base regression tree fitting
regressionTree = DecisionTreeRegressor(random_state=RANDOM_STATE)
redCard_baseModel = regressionTree.fit(X_train, y_train)
basePred_train = redCard_baseModel.predict(X_train)
basePred_test = redCard_baseModel.predict(X_test)

#plotting tree
fig, ax = matplotlib.pyplot.subplots(figsize=(28,14))
plot_tree(
    redCard_baseModel,
    feature_names=features,
    filled=True,
    max_depth= 5,                                               #displays 5 levels of nodes
    rounded = True,
    impurity= False,
    ax=ax,
)
fig.tight_layout()
output_tree_path = "redCard_baseModel.png"
fig.savefig(output_tree_path, dpi=500)  

#metrics for base regression tree
print("\n---begin base regression model metrics---\n")
print("base regression tree train Mse:  ", mean_squared_error(y_train, basePred_train))
print("base regression tree test Mse:  ", mean_squared_error(y_test, basePred_test))
print("base regression tree train r^2:", r2_score(y_train, basePred_train))
print("base regression tree test r^2:", r2_score(y_test, basePred_test))
print("base regression tree train roc auc:", roc_auc_score(y_train, basePred_train))
print("base regression tree test roc auc:", roc_auc_score(y_test, basePred_test))
print("base regression tree params", redCard_baseModel.get_params(deep=True))
print("base regression tree depth:", redCard_baseModel.get_depth())
print("base regression tree leaves:", redCard_baseModel.get_n_leaves())
print("base regression tree feature importance:", redCard_baseModel.feature_importances_)
print("\n---end base regression model metrics---\n")

#kfcv on different parameters of base regression tree
kfcv_parameters = {
    "max_depth": [3,5,7,9,11,13],
    "min_samples_leaf": [30,50,100,200,400,800],
    "min_samples_split": [50,100,200,400],
    "ccp_alpha": [0,.01,.001,.0001,.00001, .000001]
}

finding_best = GridSearchCV(
    DecisionTreeRegressor(random_state=RANDOM_STATE),
    kfcv_parameters,
    scoring ="neg_mean_sqaured_error",
    cv = 5,
    n_jobs = -1,
)
finding_best.fit(X_train, y_train)
redCard_baseBest = finding_best.best_estimator_

#metrics of best 