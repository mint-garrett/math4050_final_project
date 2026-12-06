"""
build_goals_model_linear_regression.py
Garrett Vieira MATH4050

Trains and validates a regular linear regression model to predict total goals in a soccer match.

Uses PCA for feature compression and to train a new linear regression model on compressed feature space.

"""

import numpy
import pandas
import statsmodels.api

from ISLP.models import ModelSpec, summarize

from sklearn import dummy
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import (cross_val_score, 
                                     KFold, 
                                     train_test_split)

#initial setup
goals_dataset = pandas.read_csv("goals_model.csv")
goals_X = ModelSpec(
    goals_dataset.columns.drop(
        ["match_id", "MatchDate", "Division", "HomeTeam", "AwayTeam", "TotalGoals","Month", #drop identifiers and response
         "HomeElo", "AwayElo", "P_Draw"] #2 ELO variables are collinear with mean_elo and elo_diff features, and P_draw is collinear with P_Home and P_Away
    ))
X = goals_X.fit_transform(goals_dataset)
features = list(X.columns)

(X_train, 
 X_test, 
 y_train, 
 y_test) = train_test_split(
     X, goals_dataset['TotalGoals'], test_size = .3, random_state=0
 )

#base linear regression model values
base_lin_reg = statsmodels.api.OLS(y_train,X_train)
base_lin_reg_model = base_lin_reg.fit()
base_lin_reg_yhat_train = base_lin_reg_model.predict(X_train)
base_lin_reg_yhat_test = base_lin_reg_model.predict(X_test)
base_lin_reg_rss = (base_lin_reg_model.resid**2).sum()

base_lin_reg_train_mse = mean_squared_error(y_train, base_lin_reg_yhat_train)
base_lin_reg_test_mse = mean_squared_error(y_test, base_lin_reg_yhat_test)
base_lin_reg_test_r2 = r2_score(y_test, base_lin_reg_yhat_test)

#base lin reg model values
print("\n\n---begin base lin reg model values---")
print(summarize(base_lin_reg_model))
print("\nbase linear regression training mse", base_lin_reg_train_mse)
print("base linear regression test mse", base_lin_reg_test_mse)
print("base linear regression test r^2", base_lin_reg_test_r2)
print("base linear regression rss", base_lin_reg_rss)
print("---end base lin reg model values---\n")

#fitting & evaluating null model with sklearn.dummy
null_model = dummy.DummyRegressor(strategy="mean").fit(X_train, y_train)
null_train_y_hat = null_model.predict(X_train)
null_test_y_hat = null_model.predict(X_test)

null_train_mse = mean_squared_error(y_train, null_train_y_hat)
null_test_mse = mean_squared_error(y_test, null_test_y_hat)
null_test_r2 = r2_score(y_test, null_test_y_hat)

#printing null model info
print("\n---begin null model values---\n")
print("null train mse", null_train_mse)
print("null test mse", null_test_mse)
print("null test r^2", null_test_r2)
print("---end null model values---\n")

#refitting, minus market prediction features (they dominate)
trimmed_data= ModelSpec(
    goals_dataset.columns.drop(
        ["match_id", "MatchDate", "Division", "HomeTeam", "AwayTeam", "TotalGoals", "Month",
         "HomeElo", "AwayElo", "P_Draw", "P_Home", "P_Away", "P_Over25", ##omission of pmarket values since they dominate
         "Form5Home", "Form3Home", "Form3Away", "Form5Away"]## omission of form features, they do absolutely nothing
    ))
trimmed_X = trimmed_data.fit_transform(goals_dataset)
features2 = list(trimmed_X.columns)

(trimmed_X_train, 
 trimmed_X_test, 
 trimmed_y_train, 
 trimmed_y_test) = train_test_split(
     trimmed_X, goals_dataset['TotalGoals'], test_size = .3, random_state=0
 )

#trimmed linear regression model values
trimmed_X_premodel = statsmodels.api.OLS(trimmed_y_train,trimmed_X_train)
trimmed_model = trimmed_X_premodel.fit()

trimmed_yhat_train = trimmed_model.predict(trimmed_X_train)
trimmed_yhat_test = trimmed_model.predict(trimmed_X_test)

trimmed_train_mse = mean_squared_error(trimmed_y_train, trimmed_yhat_train)
trimmed_test_mse = mean_squared_error(trimmed_y_test, trimmed_yhat_test)
trimmed_test_r2 = r2_score(trimmed_y_test, trimmed_yhat_test)
trimmed_rss = (trimmed_model.resid**2).sum()

#trimmed lin reg values
print("\n---begin trimmed lin reg model values---\n")
print(summarize(trimmed_model))
print("\ntrimmed_train_mse", trimmed_train_mse)
print("trimmed_test_mse", trimmed_test_mse)
print("trimmed_test_r2", trimmed_test_r2)
print("trimmed_rss",trimmed_rss)
print("---end trimmed lin reg model values---\n")

##KFCV on trimmed lin reg to validate results
ols = LinearRegression()
kFold = KFold(n_splits=10, shuffle=True, random_state=0) #10 splits, due to larger dataset

cv_scores = -cross_val_score(ols, trimmed_X_train, trimmed_y_train, cv=kFold,
                             scoring="neg_mean_squared_error")
ols.fit(trimmed_X_train, trimmed_y_train)

print("\n---begin KFCV for trimmed_model---\n")
print("cross validation mse :", cv_scores.mean().round(4))
print("cross validation standard error  :", (cv_scores.std() / numpy.sqrt(len(cv_scores))).round(4))
print("cross validation training MSE:", mean_squared_error(trimmed_y_train, ols.predict(trimmed_X_train)))
print("cross validation testing MSE :", mean_squared_error(trimmed_y_test, ols.predict(trimmed_X_test)))
print("\n---end KFCV for trimmed_model---\n")

##PCA on trimmed dataset
no_intercept = trimmed_X.drop(columns=["intercept"], errors="ignore")   #need to cut out intercept generated by linear regression
pca_X_train, pca_X_test, pca_y_train, pca_y_test= train_test_split(
    no_intercept, goals_dataset["TotalGoals"], test_size=.3, random_state=0)

kFold2 = KFold(n_splits=10, shuffle=True, random_state=0)
rows = []

##big for loop that performs KFCV with a blank OLS model across 6 potentia PCs
for k in range(1, pca_X_train.shape[1] + 1):
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=k)),
        ("ols", LinearRegression()),
    ])
    cv_scores = -cross_val_score(pipe, pca_X_train, pca_y_train, cv=kFold2,
                                 scoring="neg_mean_squared_error")
    pipe.fit(pca_X_train, pca_y_train)
    rows.append({
        "n_pcs": k,
        "cv_mse": cv_scores.mean(),
        "cv_se": cv_scores.std() / numpy.sqrt(len(cv_scores)),
        "train_mse": mean_squared_error(pca_y_train, pipe.predict(pca_X_train)),
        "test_mse": mean_squared_error(pca_y_test, pipe.predict(pca_X_test)),
    })

pcr_table = pandas.DataFrame(rows).set_index("n_pcs")
print("\n---begin trimmed PCA linear regression model values---\n")
print(pcr_table.round(4))
print("best k by CV:", pcr_table["cv_mse"].idxmin())
print("\n---end trimmed PCA linear regression model values---\n")

"""
---begin base lin reg model values---
               coef   std err       t  P>|t|
intercept  0.264700  0.145000   1.827  0.068
EloDiff   -0.000011  0.000000  -0.102  0.918
EloAvg    -0.000003  0.000048  -0.062  0.950
Form3Home -0.015100  0.004000  -3.587  0.000
Form5Home  0.002200  0.004000   0.624  0.532
Form3Away -0.000200  0.004000  -0.041  0.968
Form5Away -0.003700  0.004000  -1.029  0.304
P_Home     0.415200  0.233000   1.785  0.074
P_Away     0.357400  0.239000   1.494  0.135
P_Over25   4.482100  0.145000  30.848  0.000
Home_GF10  0.023300  0.017000   1.332  0.183
Home_GA10 -0.039600  0.017000  -2.360  0.018
Away_GF10  0.011400  0.017000   0.654  0.513
Away_GA10 -0.035000  0.017000  -2.073  0.038
Month      0.001500  0.002000   1.008  0.313

base linear regression training mse 2.5650137661983567
base linear regression test mse 2.5879664977153793
base linear regression test r^2 0.04817275981774605
base linear regression rss 201492.0913899457
---end base lin reg model values---


---begin null model values---

null train mse 2.697867860974802
null test mse 2.718978233652951
null test r^2 -1.1998044857186585e-05
---end null model values---

/home/garrett/miniconda3/envs/ml_venv/lib/python3.14/site-packages/sklearn/base.py:969: FutureWarning: ModelSpec will move to its own package in ISLP 0.7. `from ISLP.models import ModelSpec` (and the other tools of ISLP.models that build model matrices) will keep working, but other import paths, such as ISLP.models.model_spec, may not, and `intercept` will then default to False. This ModelSpec relies on the default of `intercept`, now True, which adds a column of ones named 'intercept' to the design: only statsmodels' models (OLS, GLM, ...) need it, as glmstar's estimators and most scikit-learn estimators fit the intercept themselves. Pass intercept=True to keep it (e.g. for statsmodels), or intercept=False to drop it.
  return self.fit(X, **fit_params).transform(X)

---begin trimmed lin reg model values---

             coef   std err       t  P>|t|
intercept  0.9439  0.077000  12.244    0.0
EloDiff    0.0005  0.000065   7.901    0.0
EloAvg     0.0003  0.000048   7.001    0.0
Home_GF10  0.3003  0.014000  21.007    0.0
Home_GA10  0.1588  0.014000  11.109    0.0
Away_GF10  0.2647  0.014000  18.614    0.0
Away_GA10  0.1696  0.014000  11.773    0.0

trimmed_train_mse 2.637657207736077
trimmed_test_mse 2.660252715576003
trimmed_test_r2 0.021586638509672573
trimmed_rss 207198.52429649982
---end trimmed lin reg model values---


---begin KFCV for trimmed_model---

cross validation mse : 2.6383
cross validation standard error  : 0.0151
cross validation training MSE: 2.6376572077360776
cross validation testing MSE : 2.6602527155760036

---begin KFCV for trimmed_model---


---begin trimmed PCA linear regression model values---

       cv_mse   cv_se  train_mse  test_mse
n_pcs                                     
1      2.6927  0.0159     2.6925    2.7120
2      2.6761  0.0157     2.6759    2.6961
3      2.6426  0.0155     2.6423    2.6627
4      2.6425  0.0155     2.6421    2.6624
5      2.6386  0.0153     2.6382    2.6608
6      2.6383  0.0151     2.6377    2.6603
best k by CV: 6

---end trimmed PCA linear regression model values---

"""