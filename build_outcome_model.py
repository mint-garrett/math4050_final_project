"""
build_outcome_model.py
Garrett Vieira MATH4050

Builds outcome_model from outcome_model.csv for a MULTINOMIAL LOGISTIC REGRESSION
that predicts the full-time result of a match (H = home win, D = draw, A = away win).

features:
cols = ["match_id", "MatchDate", "Division", "HomeTeam", "AwayTeam",      # identifiers
        "HomeElo", "AwayElo", "EloDiff",
        "Form3Home", "Form5Home", "Form3Away", "Form5Away", "Form3Diff", "Form5Diff",
        "FTResult"]                                                         # response
out = df[cols]

"""

import pandas

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, classification_report, confusion_matrix,accuracy_score
from sklearn.model_selection import (TimeSeriesSplit, GridSearchCV,train_test_split)

#setup
RANDOM_STATE = 22
raw_outcome_data = pandas.read_csv("outcome_model.csv",parse_dates=["MatchDate"]) 
##data needs to be sorted by date due to accurately predict based on FormX features
outcome_data = raw_outcome_data.sort_values("MatchDate", kind="stable").reset_index(drop=True)

X_outcome = outcome_data.drop(columns=[
    "MatchDate", 'Division', 'HomeTeam', "AwayTeam",
    "FTResult" 
])
y_outcome = outcome_data["FTResult"]

#splitting up data to preserve date order
chop = int(len(outcome_data) * .7)
X_train, X_test = X_outcome.iloc[:chop], X_outcome.iloc[chop:]
y_train, y_test = y_outcome.iloc[:chop], y_outcome.iloc[chop:]

#scaling data allows logistic model to converge faster
scaler = StandardScaler().fit(X_train)
XtrainScaled = scaler.transform(X_train).astype("float32")
XtestScaled = scaler.transform(X_test).astype("float32")

#null model
dummy = DummyClassifier(strategy="prior").fit(XtrainScaled, y_train)
dummyTrainPROB = dummy.predict_proba(XtrainScaled) ##log loss needs probabiltiies
dummyTestPROB = dummy.predict_proba(XtestScaled)
yHatTrain1 = dummy.predict(XtrainScaled) # confusion matric and accuracy need labeled predictions
yHatTest1 = dummy.predict(XtestScaled)

#null model metrics
print("\n---begin null model metrics---")
print("null model training confusion matrix\n", confusion_matrix(y_train, yHatTrain1))
print("null model test confusion matrix\n", confusion_matrix(y_test, yHatTest1))
print("null train accuracy", accuracy_score(y_train, yHatTrain1))
print("null test accuracy", accuracy_score(y_test, yHatTest1))
print("null train log loss",log_loss(y_train, dummyTrainPROB, labels=dummy.classes_)) #log loss is 
print("null test log loss",log_loss(y_test, dummyTestPROB, labels=dummy.classes_))
print("---end null model metrics---\n")


#base model
base = LogisticRegression(random_state=RANDOM_STATE).fit(XtrainScaled, y_train)
yHatTrain2 = base.predict_proba(XtrainScaled)
yHatTest2 = base.predict_proba(XtestScaled)
baseTrainPROB = base.predict(XtrainScaled)
baseTestPROB = base.predict(XtestScaled)

#base model metrics
print("\n---begin base model metrics---")
print("base model training confusion matrix\n", confusion_matrix(y_train, baseTrainPROB))
print("base model test confusion matrix\n", confusion_matrix(y_test, baseTestPROB))
print("base train accuracy", accuracy_score(y_train, baseTrainPROB))
print("base test accuracy", accuracy_score(y_test, baseTestPROB))
print("base train log loss",log_loss(y_train, yHatTrain2, labels=base.classes_))
print("base test log loss",log_loss(y_test, yHatTest2, labels=base.classes_))
print("---end base model metrics---\n")

#kfcv to test different parameters
possibilities = {
    "C": [1, 0.1, 0.01, 0.001, 0.0001, 0.00001, 0.000001],
    "solver": ["lbfgs", "newton-cg", "sag", "saga"],
    "max_iter": [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
}
cv_parameters = TimeSeriesSplit(n_splits = 5)
finding_best = GridSearchCV(
    LogisticRegression(random_state=RANDOM_STATE),
    possibilities,
    scoring = "neg_log_loss",
    cv = cv_parameters,
    n_jobs= -1,
    return_train_score= True)

outcomeBest  = finding_best.fit(XtrainScaled,y_train).best_estimator_
tunedTrainPred = outcomeBest.predict(XtrainScaled)
tunedTestPred = outcomeBest.predict(XtestScaled)
tunedTrainPROB = outcomeBest.predict_proba(XtrainScaled)
tunedTestProb = outcomeBest.predict_proba(XtestScaled)

print("\n---begin best outcome model metrics---")
print("best outcome model training confusion matrix\n", confusion_matrix(y_train, tunedTrainPred))
print("best outcome model test confusion matrix\n", confusion_matrix(y_test, tunedTestPred))
print("best outcome model train accuracy", accuracy_score(y_train, tunedTrainPred))
print("best outcome model test accuracy", accuracy_score(y_test, tunedTestPred))
print("best outcome model parameters", outcomeBest.get_params())
print("best train log loss",log_loss(y_train, tunedTrainPROB, labels=outcomeBest.classes_))
print("best test log loss",log_loss(y_test, tunedTestProb, labels=outcomeBest.classes_))
print("---end best outcome model metrics---\n")

'''
---begin null model metrics---
null model training confusion matrix
 [[    0     0 26655]
 [    0     0 26444]
 [    0     0 44914]]
null model test confusion matrix
 [[    0     0 12846]
 [    0     0 11032]
 [    0     0 18128]]
null train accuracy 0.4582453348025262
null test accuracy 0.43155739656239583
null train log loss 1.0651676537201247
null test log loss 1.079035696406729
---end null model metrics---


---begin base model metrics---
base model training confusion matrix
 [[10089     0 16566]
 [ 5985     0 20459]
 [ 6076     0 38838]]
base model test confusion matrix
 [[ 5044     0  7802]
 [ 2572     0  8460]
 [ 2504     0 15624]]
base train accuracy 0.4991888831073429
base test accuracy 0.49202494881683567
base train log loss 1.0084922313690186
base test log loss 1.0162253379821777
---end base model metrics---

---begin best outcome model metrics---
best outcome model training confusion matrix
 [[10089     0 16566]
 [ 5985     0 20459]
 [ 6076     0 38838]]
best outcome model test confusion matrix
 [[ 5044     0  7802]
 [ 2572     0  8460]
 [ 2504     0 15624]]
best outcome model train accuracy 0.4991888831073429
best outcome model test accuracy 0.49202494881683567
best outcome model parameters {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': 0.0, 'max_iter': 100, 'n_jobs': None, 'penalty': 'deprecated', 'random_state': 22, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
best train log loss 1.0084922313690186
best test log loss 1.0162253379821777
---end best outcome model metrics---
'''