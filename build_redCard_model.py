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
from sklearn.model_selection import (cross_val_predict, 
                                    GridSearchCV, 
                                    train_test_split, 
                                    StratifiedKFold)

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
    stratify= y_redCard,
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
importances = pandas.Series(
    redCard_baseModel.feature_importances_, 
    index = X_train.columns,
).sort_values(ascending =False)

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
print("base regression tree feature importance:", importances)
print("\n---end base regression model metrics---\n")

#kfcv on different parameters of base regression tree
kfcv_parameters = {
    "max_depth": [3,5,7,9,11,13],
    "min_samples_leaf": [30,50,100,200,400,800],
    "min_samples_split": [50,100,200,400],
    "ccp_alpha": [0,.01,.001,.0001,.00001, .000001]
}
cv_parameters = StratifiedKFold(
    n_splits = 5, 
    shuffle = True,
    random_state = RANDOM_STATE)

finding_best = GridSearchCV(
    DecisionTreeRegressor(random_state=RANDOM_STATE),
    kfcv_parameters,
    scoring ="neg_mean_squared_error",
    cv = cv_parameters,
    n_jobs = -1,
)
finding_best.fit(X_train, y_train)
redCard_tunedBest = finding_best.best_estimator_
tuned_predTrain = redCard_tunedBest.predict(X_train)
tuned_predTest = redCard_tunedBest.predict(X_test)

importance2 = pandas.Series(
    redCard_tunedBest.feature_importances_, 
    index = X_train.columns,
).sort_values(ascending =False)

#metrics of best
print("\n---begin kfcv tuned regression model metrics---\n")
print("kfcv regression tree train Mse:  ", mean_squared_error(y_train, tuned_predTrain))
print("kfcv regression tree test Mse:  ", mean_squared_error(y_test, tuned_predTest))
print("kfcv regression tree train r^2:", r2_score(y_train, tuned_predTrain))
print("kfcv regression tree test r^2:", r2_score(y_test, tuned_predTest))
print("kfcv regression tree train roc auc:", roc_auc_score(y_train, tuned_predTrain))
print("kfcv regression tree test roc auc:", roc_auc_score(y_test, tuned_predTest))
print("kfcv regression tree params", redCard_tunedBest.get_params(deep=True))
print("kfcv regression tree depth:", redCard_tunedBest.get_depth())
print("kfcv regression tree leaves:", redCard_tunedBest.get_n_leaves())
print("kfcv regression tree feature importance:", importance2)
print("\n---end kfcv tuned regression model metrics---\n")

#plotting best
fig1, ax1 = matplotlib.pyplot.subplots(figsize=(28,14))
plot_tree(
    redCard_tunedBest,
    feature_names=features,
    filled=True,
    max_depth= 5,
    rounded = True,
    impurity= False,
    ax=ax1,
)
fig1.tight_layout()
output_tree_path = "redCard_tunedBest.png"
fig1.savefig(output_tree_path, dpi=500)  

"""
---begin null model metrics---

red card rate in dataset: 0.17645874298168723
null train Mse:   0.14532105500701006
null test Mse:   0.14533082393343602
null train r^2: 0.0
null test r^2: -1.5682548593076717e-09
null train roc auc: 0.5
 null test roc auc: 0.5
---end null model metrics---


---begin base regression model metrics---

base regression tree train Mse:   0.00012634937180671705
base regression tree test Mse:   0.29173768306876846
base regression tree train r^2: 0.9991305501339732
base regression tree test r^2: -1.0074040429297249
base regression tree train roc auc: 0.9999997866206154
base regression tree test roc auc: 0.5230827365579546
base regression tree params {'ccp_alpha': 0.0, 'criterion': 'squared_error', 'max_depth': None, 'max_features': None, 'max_leaf_nodes': None, 'min_impurity_decrease': 0.0, 'min_samples_leaf': 1, 'min_samples_split': 2, 'min_weight_fraction_leaf': 0.0, 'monotonic_cst': None, 'random_state': 15, 'splitter': 'best'}
base regression tree depth: 58
base regression tree leaves: 18062
base regression tree feature importance: P_Home          0.264502
P_Away          0.262292
TotalFouls      0.101149
HomeFouls       0.096415
AwayFouls       0.096294
HTAway          0.041557
TotalYellows    0.040554
HTHome          0.036627
HomeYellow      0.031280
AwayYellow      0.029330
dtype: float64

---end base regression model metrics---


---begin kfcv tuned regression model metrics---

kfcv regression tree train Mse:   0.14055511020301448
kfcv regression tree test Mse:   0.14073356190830277
kfcv regression tree train r^2: 0.03279596892388159
kfcv regression tree test r^2: 0.031633081544578445
kfcv regression tree train roc auc: 0.6249170652987021
kfcv regression tree test roc auc: 0.6223948193579036
kfcv regression tree params {'ccp_alpha': 1e-05, 'criterion': 'squared_error', 'max_depth': 5, 'max_features': None, 'max_leaf_nodes': None, 'min_impurity_decrease': 0.0, 'min_samples_leaf': 800, 'min_samples_split': 50, 'min_weight_fraction_leaf': 0.0, 'monotonic_cst': None, 'random_state': 15, 'splitter': 'best'}
kfcv regression tree depth: 5
kfcv regression tree leaves: 22
kfcv regression tree feature importance: TotalYellows    0.922647
TotalFouls      0.027547
HomeFouls       0.017784
AwayYellow      0.009409
AwayFouls       0.007601
P_Away          0.006736
P_Home          0.004995
HTHome          0.003281
HomeYellow      0.000000
HTAway          0.000000
dtype: float64

---end kfcv tuned regression model metrics---
"""