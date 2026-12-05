'''
build_comeback_model.py
Garrett Vieira MATH4050

Trains and validates a random forest to determine if a given soccer team may win or draw at full time, given they are losing at half time.

The leading team is the team that is winning at a particular instant, while the trailing team is the one losing at a given time.

'''

import numpy
import pandas
import matplotlib.pyplot
from ISLP.models import ModelSpec
import sklearn.model_selection

from sklearn.dummy import DummyClassifier
from sklearn.tree import plot_tree
from sklearn.metrics import (accuracy_score, 
                             r2_score, 
                             classification_report, 
                             confusion_matrix, 
                             precision_recall_curve,
                             brier_score_loss,
                             roc_auc_score)
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict

#initial setup
comeback_dataset = pandas.read_csv("comeback_model.csv")         #scan in comeback_model.csv as pandas df

categorical_columns = ['trailing_team', 'leading_team']
for col in categorical_columns:
    comeback_dataset[col] = comeback_dataset[col].astype('category')
model = ModelSpec(comeback_dataset.columns.drop(
    ['match_id','MatchDate','Division','comeback',"trailing_team", 'leading_team']), 
    intercept = False)                                          #removes identifiers from model matrix, #builds model from specified columns of comeback_dataset 
X = model.fit_transform(comeback_dataset)                       #fits dataset to 
features = list(X.columns)                                      #creats obj with feature names
X_num = numpy.asarray(X)                                        #transforms X into a matrix

#training/test dataset creation
(X_train, 
 X_test,                                                        #creates training, test splits
 y_train,                                                       
 y_test) = sklearn.model_selection.train_test_split(            #sets response var as comeback column, and 30% of data for training, with the same randomness(?)
 X, comeback_dataset['comeback'], test_size=.3, random_state=0) 

#null model fitting
null_model = DummyClassifier(strategy="prior")
null_model.fit(X_train, y_train)                                #fits null mode
null_pred = null_model.predict(X_test)
null_proba = null_model.predict_proba(X_test)[:,1]

#null model metrics
print("---begin null model metrics---\n\n")
print("base rate (train):", y_train.mean())
print("null test error:  ", 1 - accuracy_score(y_test, null_pred))
print("null test accuracy:    ", accuracy_score(y_test, null_pred))
print(confusion_matrix(y_test, null_pred))
print(classification_report(y_test, null_pred, zero_division=0))
print("null AUC:", roc_auc_score(y_test, null_proba))
print("---end null model metrics---\n\n")

#model fitting
comeback_forest = RandomForestClassifier(                       #defines random forest parameters
    max_features='sqrt',                                        #number of random features is the sqrt(features)
    n_estimators = 500,                                         #500 trees 
    class_weight="balanced_subsample",                          #tells RF to adjust for class imbalance as this df is imbalanced
    random_state=0,
    verbose=1)
comeback_forest.fit(X_train, y_train)                           #trains model on training data
y_hat_train = comeback_forest.predict(X_train)                  #model response to training data
y_hat_test = comeback_forest.predict(X_test)                    #model response to test data

#comeback_forest metrics
test_mse = numpy.mean((y_test - y_hat_test)**2)                 #test mse
train_mse = numpy.mean((y_train - y_hat_train)** 2)             #training mse
r_squared = r2_score(y_test, y_hat_test)                        #r^2 value
p_test = comeback_forest.predict_proba(X_test)[:,1]             #predicted probablities for test set
predicted_y = (p_test >= .5).astype(int)                        #if the predicted probability is >=.5
roc_auc_score_here = roc_auc_score(y_test,p_test)               #roc_auc score for evaluating feature usefullness
accuracy = accuracy_score(y_test, predicted_y)                  #overall accuracy score
confusion_mat = confusion_matrix(y_test, predicted_y)           #sklearn's own confusion matrix
classif_report = classification_report(y_test, predicted_y)     #more datapoints, not sure what they mean

#printing to terminal
print("---untuned comeback_forest parameters---\n\n")
print("test_mse: ", test_mse)
print("train_mse", train_mse)
print("r^2", r_squared)
print("accuracy",accuracy)
print('roc auc score', roc_auc_score_here)
print(confusion_mat)
print(classif_report)
print("---end untuned comeback_forest parameters---\n\n")

#displaying a singular sample tree
singular_tree = comeback_forest.estimators_[0]                  #picks one tree
fig, ax = matplotlib.pyplot.subplots(figsize=(28,14))           #defines figure size
plot_tree(
    singular_tree,
    feature_names=features,
    class_names = ["leader holds", "comeback"],                 #defines output class names
    filled=True,
    max_depth= 5,                                               #displays 5 levels of nodes
    rounded = True,
    impurity= False,
    ax=ax,
)
fig.tight_layout()
output_tree_path = "comeback_tree_example.png"
fig.savefig(output_tree_path, dpi=500)                          #saves tree as png file

#performing kfcv
kfcv_parameters = {"min_samples_leaf": [1,5,20,100,200,400,800],
                   "max_features":[2,4,6,8,10,"sqrt"]}

cv_parameters = sklearn.model_selection.StratifiedKFold(
    n_splits = 5, 
    shuffle = True, 
    random_state = 0)

random_forest = RandomForestClassifier(
    n_estimators=100, 
    class_weight="balanced_subsample",
    random_state=0,
    n_jobs=-1)

finding_best = sklearn.model_selection.GridSearchCV(
    random_forest,
    kfcv_parameters,
    scoring = "roc_auc",
    cv = cv_parameters,
    n_jobs= -1,
    verbose=2,
    return_train_score= True)

finding_best.fit(X_train, y_train)

best_model = RandomForestClassifier(
    **{**random_forest.get_params(), 
       **finding_best.best_params_,
       "n_estimators":500})

#best fit frokm kfcv validation
best_model.fit(X_train, y_train)
best_prediction = best_model.predict_proba(X_test)[:,1]
best_model_predicted_y = (best_prediction >= .5).astype(int) 
print("---tuned model results---")
print("test AUC", roc_auc_score(y_test, best_prediction))
print(f"confusion matrix at classifcation threshold of .5:\n{confusion_matrix(y_test,(best_prediction >=.5).astype(int))}")
print(f"classifcation report from best_model:\n{classification_report(y_test,best_model_predicted_y)}")

print(f"the parameters of best_model from KFCV: {finding_best.best_params_}")
print(f"the mean cross-validated ROC AUC score of the best_model: {finding_best.best_score_}")
results = pandas.DataFrame(finding_best.cv_results_)
# Note: "mean_test_score" and "mean_train_score" refer to mean ROC AUC, not accuracy.
print(results[["param_min_samples_leaf", "param_max_features",
               "mean_train_score", "mean_test_score", "std_test_score"]].rename(
    columns={"mean_train_score": "mean_train_roc_auc", "mean_test_score": "mean_test_roc_auc"}))
print(f"full results output {results}")
