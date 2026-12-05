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

from sklearn.tree import plot_tree
from sklearn.metrics import accuracy_score, log_loss, r2_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.ensemble import RandomForestClassifier

#initial setup
comeback_dataset = pandas.read_csv("comeback_model.csv")          #scan in comeback_model.csv as pandas df
categorical_columns = ['trailing_team', 'leading_team']
for col in categorical_columns:
    comeback_dataset[col] = comeback_dataset[col].astype('category')
model = ModelSpec(comeback_dataset.columns.drop(
    ['match_id','MatchDate','Division','comeback']), 
    intercept = False)                                          #removes identifiers from model matrix, #builds model from specified columns of comeback_dataset 
X = model.fit_transform(comeback_dataset)                       #fits dataset to 
features = list(X.columns)                                      #creats obj with feature names
X_num = numpy.asarray(X)                                        #transforms X into a matrix

#model fitting
(X_train, 
 X_test,                                                        #creates training, test splits
 y_train,                                                       
 y_test) = sklearn.model_selection.train_test_split(            #sets response var as comeback column, and 30% of data for training, with the same randomness(?)
 X, comeback_dataset['comeback'], test_size=.3, random_state=0)

comeback_forest = RandomForestClassifier(
    max_features='sqrt', 
    n_estimators = 500,
    class_weight="balanced_subsample",
    random_state=0,
    n_jobs = -1)
comeback_forest.fit(X_train, y_train)
y_hat_train = comeback_forest.predict(X_train)
y_hat_test = comeback_forest.predict(X_test)

#important datapoints
test_mse = numpy.mean((y_test - y_hat_test)**2)
train_mse = numpy.mean((y_train - y_hat_train)** 2)
r_squared = r2_score(y_test, y_hat_test)
p_test = comeback_forest.predict_proba(X_test)[:,1]
predicted_y = (p_test >= .5).astype(int)
roc_auc_score_here = roc_auc_score(y_test,p_test)
accuracy = accuracy_score(y_test, predicted_y)
confusion_mat = confusion_matrix(y_test, predicted_y)
classif_report = classification_report(y_test, predicted_y)

#printing to terminal
print("test_mse: ", test_mse)
print("train_mse", train_mse)
print("r^2", r_squared)
print("accuracy",accuracy)
print('roc auc score', roc_auc_score_here)
print(confusion_mat)
print(classif_report)

#displaying a singular sample tree
singular_tree = comeback_forest.estimators_[0]
fig, ax = matplotlib.pyplot.subplots(figsize=(28,14))
plot_tree(
    singular_tree,
    feature_names=features,
    class_names = ["leader holds", "comeback"],
    filled=True,
    max_depth= 5,
    rounded = True,
    impurity= False,
    ax=ax,
)
fig.tight_layout()
fig.savefig("comeback_tree_example.png", dpi=500)

#performing kfcv
kfcv_parameters = {"min_samples_leaf": [1,5,20,100],
                   "max_features":["sqrt", .3]}

cv_parameters = sklearn.model_selection.StratifiedKFold(
    n_splits = 5, 
    shuffle = True, 
    random_state = 0)

finding_best = sklearn.model_selection.GridSearchCV(
    comeback_forest,
    kfcv_parameters,
    scoring = "roc_auc",
    cv = cv_parameters,
    n_jobs= 1,
    return_train_score= True
)

finding_best.fit(X_train, y_train)

print(finding_best.best_params_, finding_best.best_score_)
results = pandas.DataFrame(finding_best.cv_results_)
print(results.info())
print(results[["param_min_samples_leaf", "param_max_features",
               "mean_train_score", "mean_test_score", "std_test_score"]])