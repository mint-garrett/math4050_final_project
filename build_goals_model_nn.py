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
                epochs=160, batch_size=32,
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
    verbose=2,
    return_train_score= True)

finding_best.fit(X_train_floatNscaled, y_train)

best_model = finding_best.best_estimator_
kfcv_test_yhat = best_model.predict(X_test_floatNscaled)
best_kfcv_test_mse = mean_squared_error(y_test, kfcv_test_yhat)

results = pandas.DataFrame(finding_best.cv_results_)
table = pandas.DataDrame({
    "hidden_layers": results["param_hidden_layer_sizes"],
    "activation": results["param_activation"],
    "alpha": results["param_alpha"],
    "avg_cv_mse_across_5_folds": -results["mean_train_score"],
    "avg_train_mse_across_folds": -results["mean_train_score"],
}).sort_values("avg_cv_mse_across_5_folds").reset_index(drop=True)
pandas.set_option("display.max_rows", None, "display.width", 200)

print("\n---begin kfcv tuned nn model values---\n")
print(table)
print(f"best model parameters: {best_model.best_params}")
print(f"best model test mse {best_kfcv_test_mse}")
print("\n---end kfcv tuned nn model values---\n")

#to do, nn on PCA components

## PCA on all X feature matrices
"""
pca = PCA(n_components=.95).fit(X_train_floatNscaled)
X_trainPCA = pca.transform(X_train_floatNscaled).astype('float32')
X_validationPCA = pca.transform(X_val_floatNscaled).astype('float32')
X_testPCA = pca.transform(X_test_floatNscaled).astype('float32')

(pca_model1, pca_history1, pca_best_epoch, pca_used_epoch) = train_model(
    X_trainPCA, y_train, hidden_layers=[15, 7], 
    X_val = X_validationPCA, y_val =y_validation,
    epochs=200, early_stopping=True, patience=25,
)

pca_test_loss, pca_test_mse, pca_test_r2 = model1.evaluate(X_test_floatNscaled, y_test, verbose=2)

print("---begin pca neural network values---")
print(f"best epoch: {pca_best_epoch}, epochs actually run: {pca_used_epoch}")
print(f"train mse: {pca_history1['mse'][pca_best_epoch-1]}")
print(f"val mse: {pca_history1['val_mse'][pca_best_epoch-1]}")
print(f"val r^2: {pca_history1['val_r2'][pca_best_epoch-1]}")
print(f"test mse: {pca_test_mse}")
print(f"test r^2: {pca_test_r2}")
print("---end pca neural network values---")

## to do, kfcv on PCA nn

pca_kfcv_parameters = {"early_stopping": [True, False],
                   "hidden_layer_sizes":[(10,), (20,), (10,20), (20,10)],
                   "alpha":[.1, .01, .001, .0001, .00001, .000001],
                   "activation":['relu', 'tanh', 'logistic']
                   }

pca_cv_parameters = KFold(n_splits = 5, shuffle = True, random_state = 0)

pca_sample_nn = MLPRegressor()

pca_finding_best = GridSearchCV(
    sample_nn,
    kfcv_parameters,
    scoring = "neg_mean_squared_error",
    cv = cv_parameters,
    n_jobs= -1,
    verbose=2,
    return_train_score= True)

pca_finding_best.fit(X_train_floatNscaled, y_train)

pca_best_model = finding_best.best_estimator_
pca_kfcv_test_yhat = best_model.predict(X_test_floatNscaled)
pca_best_kfcv_test_mse = mean_squared_error(y_test, kfcv_test_yhat)

results = pandas.DataFrame(finding_best.cv_results_)
table = pandas.DataDrame({
    "hidden_layers": results["param_hidden_layer_sizes"],
    "activation": results["param_activation"],
    "alpha": results["param_alpha"],
    "avg_cv_mse_across_5_folds": -results["mean_train_score"],
    "avg_train_mse_across_folds": -results["mean_train_score"],
}).sort_values("avg_cv_mse_across_5_folds").reset_index(drop=True)
pandas.set_option("display.max_rows", None, "display.width", 200)

print("\n---begin kfcv tuned nn model values---\n")
print(table)
print(f"best model parameters: {best_model.best_params}")
print(f"best model test mse {best_kfcv_test_mse}")
print("\n---end kfcv tuned nn model values---\n")
"""
## to do plot results


"""
null model test mse 2.7406244607884847
null model test r^2 -0.00026266027349297616
best epoch: 26, epochs actually run: 26
train mse: 2.5672531127929688
val mse: 2.5636801719665527
val r^2: 0.046151697635650635
test mse: 2.6154284477233887
test r^2: 0.04543095827102661


"""