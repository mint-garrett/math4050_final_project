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
         "Form5Home", "Form3Away", "Form5Away"]## omission of these three form features, they do absolutely nothing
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
        "average_cv_test_mse_across_10_folds": cv_scores.mean(),
        "train_mse_for_k": mean_squared_error(pca_y_train, pipe.predict(pca_X_train)),
        "test_mse_for_k": mean_squared_error(pca_y_test, pipe.predict(pca_X_test)),
    })

pcr_table = pandas.DataFrame(rows).set_index("n_pcs")
print("\n---begin trimmed PCA linear regression model values---\n")
print(pcr_table)
print("best k by CV:", pcr_table["average_cv_mse_across_10_folds"].idxmin())
print("\n---end trimmed PCA linear regression model values---\n")

"""

---begin base lin reg model values---
               coef   std err       t  P>|t|
intercept  0.276600  0.144000   1.915  0.055
EloDiff   -0.000011  0.000000  -0.104  0.917
EloAvg    -0.000004  0.000048  -0.076  0.939
Form3Home -0.015100  0.004000  -3.592  0.000
Form5Home  0.002200  0.004000   0.623  0.533
Form3Away -0.000200  0.004000  -0.041  0.967
Form5Away -0.003700  0.004000  -1.030  0.303
P_Home     0.410300  0.233000   1.764  0.078
P_Away     0.351800  0.239000   1.471  0.141
P_Over25   4.483700  0.145000  30.861  0.000
Home_GF10  0.023800  0.017000   1.361  0.173
Home_GA10 -0.039300  0.017000  -2.345  0.019
Away_GF10  0.011900  0.017000   0.686  0.493
Away_GA10 -0.034600  0.017000  -2.053  0.040

base linear regression training mse 2.5650469519698693
base linear regression test mse 2.588041453469444
base linear regression test r^2 0.048145191868705806
base linear regression rss 201494.6982650411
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
intercept  0.9842  0.078000  12.634    0.0
EloDiff    0.0005  0.000065   8.023    0.0
EloAvg     0.0003  0.000048   7.033    0.0
Form3Home -0.0110  0.003000  -3.596    0.0
Home_GF10  0.3207  0.015000  20.852    0.0
Home_GA10  0.1389  0.015000   9.062    0.0
Away_GF10  0.2660  0.014000  18.697    0.0
Away_GA10  0.1687  0.014000  11.714    0.0

trimmed_train_mse 2.6372230819638367
trimmed_test_mse 2.6597028654346087
trimmed_test_r2 0.02178886768963284
trimmed_rss 207164.4219805872
---end trimmed lin reg model values---


---begin KFCV for trimmed_model---

cross validation mse : 2.6379
cross validation standard error  : 0.0152
cross validation training MSE: 2.6372230819638367
cross validation testing MSE : 2.6597028654346087

---end KFCV for trimmed_model---


---begin trimmed PCA linear regression model values---

       average_cv_mse_across_10_folds  train_mse_for_k  test_mse_for_k
n_pcs                                                                 
1                              2.6866           2.6865          2.7060
2                              2.6816           2.6814          2.7021
3                              2.6439           2.6436          2.6640
4                              2.6427           2.6423          2.6640
5                              2.6423           2.6418          2.6635
6                              2.6379           2.6374          2.6598
7                              2.6379           2.6372          2.6597
best k by CV: 6


"""