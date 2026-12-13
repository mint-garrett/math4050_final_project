"""
build_goals_model_nn.py
Garrett Vieira MATH4050

Trains and validates a regression neural network model to predict total goals in a soccer match.

Uses PCA for feature compression and to train a new neural network model on compressed feature space.

"""

import numpy
import pandas
import tensorflow

from ISLP.models import ModelSpec, summarize

from tensorflow import keras

from sklearn import dummy
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA
from sklearn.model_selection import (cross_val_score, 
                                     KFold,
                                     GridSearchCV,
                                     train_test_split)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error

#initial setup
goals_dataset = pandas.read_csv("goals_model.csv")
SEED = 15
X = goals_dataset.drop(columns=
    ["match_id", "MatchDate", "Division", "HomeTeam", "AwayTeam", "TotalGoals","Month", #drop identifiers and response, same reasons as lin reg model
    "HomeElo", "AwayElo", "P_Draw"]) #2 ELO variables are collinear with mean_elo and elo_diff features, and P_draw is collinear with P_Home and P_Away)
y = goals_dataset["TotalGoals"]

#70 of goals_dataset for training, 30% held for test/validation
X_train, X_holdout, y_train, y_holdout = train_test_split(
    X, y, test_size=.3, random_state=SEED
)
#splits holdouts evenly into test and validation 
X_validation, X_test, y_validation, y_test = train_test_split(
    X_holdout, y_holdout, test_size=0.5, random_state=SEED
)

#scaling to standardize all X_.... feature matrices
scaler = StandardScaler().fit(X_train)
X_train_floatNscaled = scaler.transform(X_train).astype("float32")
X_val_floatNscaled = scaler.transform(X_validation).astype("float32")
X_test_floatNscaled = scaler.transform(X_test).astype("float32")

##null model
null_model = dummy.DummyRegressor().fit(X_train_floatNscaled,y_train)
null_model_yHatVal = null_model.predict(X_val_floatNscaled)
null_model_TestMSe = mean_squared_error(y_test, null_model_yHatVal)
null_model_r2 = r2_score(y_test, null_model_yHatVal)

print("\n---begin null model---\n")
print("null model test mse", null_model_TestMSe)
print("null model test r^2", null_model_r2)
print("\n---end null model---\n")

#function to build model with parameters - from ann_two_moons_lab
def build_model(input, hidden_layers, learning_rate, regularization,
                penalty_strength, dropout_rate):
    penalty = None
    if regularization == "l1":
        penalty = keras.regularizers.L1(penalty_strength)
    elif regularization == "l2":
        penalty = keras.regularizers.L2(penalty_strength)

    model = keras.Sequential([keras.Input(shape=(input,))])
    for width in hidden_layers:
        model.add(keras.layers.Dense(width, activation="relu",
                                     kernel_regularizer=penalty))
        if dropout_rate > 0:
            model.add(keras.layers.Dropout(dropout_rate))
    model.add(keras.layers.Dense(1)) ##changed to 1 for linear output

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=[keras.metrics.MeanSquaredError(name="mse"),
                 keras.metrics.R2Score(name="r2")],
    )
    return model

#function for training model - from ann_two_moons_lab
def train_model(X_fit, y_fit, hidden_layers, 
                X_val, y_val,
                epochs=200, batch_size=32,
                learning_rate=0.001, regularization="none",
                penalty_strength=0.001, dropout_rate=0.0,
                early_stopping=False, patience=25):
    keras.utils.set_random_seed(SEED)
    model = build_model(X_fit.shape[1],hidden_layers, learning_rate, regularization,
                        penalty_strength, dropout_rate)
    callbacks = []
    if early_stopping:
        callbacks.append(keras.callbacks.EarlyStopping(
            monitor="val_loss", mode="min", patience=patience,
            restore_best_weights=True,
        ))

    history = model.fit(
        X_fit, y_fit,
        validation_data=(X_val, y_val),
        batch_size=batch_size,
        epochs=epochs, 
        callbacks=callbacks, 
        shuffle=True, 
        verbose=0,
    ).history

    best_epoch = int(numpy.argmin(history["val_loss"])) + 1
    used_epoch = best_epoch if early_stopping else len(history["val_loss"])
    output_tuple = (model, history, best_epoch, used_epoch)
    return output_tuple

(model1, history1, best_epoch, used_epoch) = train_model(
    X_train_floatNscaled, y_train, hidden_layers=[15, 7], 
    X_val = X_val_floatNscaled, y_val =y_validation,
    epochs=200, early_stopping=True, patience=25,

)

test_loss, test_mse, test_r2 = model1.evaluate(X_test_floatNscaled, y_test, verbose=2)

print("---begin neural network values---")
print(f"best epoch: {best_epoch}, epochs actually run: {used_epoch}")
print(f"train mse: {history1['mse'][best_epoch-1]}")
print(f"val mse: {history1['val_mse'][best_epoch-1]}")
print(f"val r^2: {history1['val_r2'][best_epoch-1]}")
print(f"test mse: {test_mse}")
print(f"test r^2: {test_r2}")
print("---end neural network values---")

#performing kfcv
kfcv_parameters = {"early_stopping": [True, False],
                   "hidden_layer_sizes":[(10,), (20,), (10,20), (20,10)],
                   "alpha":[.1, .01, .001, .0001, .00001, .000001],
                   "activation":['relu', 'tanh', 'logistic']
                   }

cv_parameters = KFold(n_splits = 5, shuffle = True, random_state = 0)

sample_nn = MLPRegressor()

finding_best = GridSearchCV(
    sample_nn,
    kfcv_parameters,
    scoring = "neg_mean_squared_error",
    cv = cv_parameters,
    n_jobs= -1,
    return_train_score= True)

finding_best.fit(X_train_floatNscaled, y_train)

best_model = finding_best.best_estimator_
kfcv_test_yhat = best_model.predict(X_test_floatNscaled)
best_kfcv_test_mse = mean_squared_error(y_test, kfcv_test_yhat)
best_params = best_model.get_params()

results = pandas.DataFrame(finding_best.cv_results_)
table = pandas.DataFrame({
    "hidden_layers": results["param_hidden_layer_sizes"],
    "activation": results["param_activation"],
    "alpha": results["param_alpha"],
    "avg_cv_mse_across_5_folds": -results["mean_train_score"],
    "avg_train_mse_across_folds": -results["mean_train_score"],
}).sort_values("avg_cv_mse_across_5_folds").reset_index(drop=True)
pandas.set_option("display.max_rows", None, "display.width", 200)

print("\n---begin kfcv tuned nn model values---\n")
print(table)
print(f"best model parameters: {best_params}")
print(f"best model test mse {best_kfcv_test_mse}")
print("\n---end kfcv tuned nn model values---\n")

## PCA on all X feature matrices

pca = PCA(n_components=.95).fit(X_train_floatNscaled)
X_trainPCA = pca.transform(X_train_floatNscaled).astype('float32')
X_testPCA = pca.transform(X_test_floatNscaled).astype('float32')

pca_pipe = Pipeline([
    ("pca", PCA()),
    ("mlp", MLPRegressor(
        hidden_layer_sizes=best_params["hidden_layer_sizes"],
        activation=best_params["activation"],
        alpha=best_params["alpha"],
        max_iter=200, early_stopping=True,
        n_iter_no_change=15, random_state=0)),
])

pca_kfcv_parameters = {"pca__n_components": list(range(1, 11))}

pca_finding_best = GridSearchCV(
    pca_pipe, pca_kfcv_parameters,
    scoring="neg_mean_squared_error",
    cv=KFold(n_splits=5, shuffle=True, random_state=0),
    n_jobs=-1, verbose=1, return_train_score=True)

pca_finding_best.fit(X_train_floatNscaled, y_train)

pca_best_model = pca_finding_best.best_estimator_
pca_best_kfcv_test_mse = mean_squared_error(
    y_test, pca_best_model.predict(X_test_floatNscaled))

pca_results = pandas.DataFrame(pca_finding_best.cv_results_)
pca_table = pandas.DataFrame({
    "n_pcs": pca_results["param_pca__n_components"],
    "avg_cv_mse_across_5_folds": -pca_results["mean_test_score"],
    "cv_mse_std": pca_results["std_test_score"],
    "avg_train_mse_across_folds": -pca_results["mean_train_score"],
}).sort_values("avg_cv_mse_across_5_folds").reset_index(drop=True)

test_mse_for_k = []
for n_pcs in pca_table["n_pcs"]:
    pipe = Pipeline([
        ("pca", PCA(n_components=n_pcs)),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=best_params["hidden_layer_sizes"],
            activation=best_params["activation"],
            alpha=best_params["alpha"],
            max_iter=200, early_stopping=True,
            n_iter_no_change=15, random_state=0)),
    ])
    pipe.fit(X_train_floatNscaled, y_train)
    X_test_pca = PCA(n_components=n_pcs).fit(X_train_floatNscaled).transform(X_test_floatNscaled)
    y_pred_pca = pipe.predict(X_test_floatNscaled)
    test_mse_for_k.append(mean_squared_error(y_test, y_pred_pca))
pca_table['test_mse_for_k'] = test_mse_for_k

print("---begin pca neural network values---")
print(pca_table)
print("best params:", pca_finding_best.best_params_)
print("best model test mse:", pca_best_kfcv_test_mse)
print("---begin pca neural network values---")


"""
---begin null model---

null model test mse 2.7406244607884847
null model test r^2 -0.00026266027349297616

---end null model---
---begin neural network values---
best epoch: 35, epochs actually run: 35
train mse: 2.5665078163146973
val mse: 2.571014404296875
val r^2: 0.04342293739318848
test mse: 2.619032382965088
test r^2: 0.04411560297012329
---end neural network values---

best model parameters: {'activation': 'logistic', 'alpha': 0.1, 'batch_size': 'auto', 'beta_1': 0.9, 'beta_2': 0.999, 'early_stopping': False, 'epsilon': 1e-08, 'hidden_layer_sizes': (10, 20), 'learning_rate': 'constant', 'learning_rate_init': 0.001, 'loss': 'squared_error', 'max_fun': 15000, 'max_iter': 200, 'momentum': 0.9, 'n_iter_no_change': 10, 'nesterovs_momentum': True, 'power_t': 0.5, 'random_state': None, 'shuffle': True, 'solver': 'adam', 'tol': 0.0001, 'validation_fraction': 0.1, 'verbose': False, 'warm_start': False}
best model test mse 2.6086121491090037

---end kfcv tuned nn model values---

---begin pca neural network values---
   n_pcs  avg_cv_mse_across_5_folds  cv_mse_std  avg_train_mse_across_folds  test_mse_for_k
0      9                   2.569553    0.011056                    2.568286        2.609166
1     10                   2.569811    0.011311                    2.568671        2.608228
2      8                   2.576794    0.010036                    2.575844        2.616477
3      7                   2.584647    0.011910                    2.583106        2.625486
4      6                   2.587945    0.010768                    2.586496        2.630045
5      5                   2.588585    0.011844                    2.587471        2.630720
6      4                   2.589467    0.010066                    2.588309        2.630399
7      3                   2.593144    0.010590                    2.592729        2.631989
8      2                   2.651977    0.011528                    2.650905        2.698758
9      1                   2.660834    0.010934                    2.660125        2.705007
best params: {'pca__n_components': 9}
best model test mse: 2.6091664295197767
---begin pca neural network values---

"""