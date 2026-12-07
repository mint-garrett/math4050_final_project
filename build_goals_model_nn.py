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
from sklearn.decomposition import PCA
from sklearn.model_selection import (cross_val_score, 
                                     KFold, 
                                     train_test_split)
from sklearn.preprocessing import StandardScaler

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
null_model_TestMSe = numpy.mean((y_validation-null_model_yHatVal)**2)
null_model_r2 = 1 - ((y_validation-null_model_yHatVal)**2)/(y_validation - numpy.mean(y_validation))

print("null model test mse", null_model_TestMSe)
print("null model test r^2", null_model_r2)

## PCA on all X feature matrices
pca = PCA(n_components=.95).fit(X_train_floatNscaled)
X_trainPCA = pca.transform(X_train_floatNscaled).astype('float32')
X_validationPCA = pca.transform(X_val_floatNscaled).astype('float32')
X_testPCA = pca.transform(X_test_floatNscaled).astype('float32')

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
print("keys",history1.keys())
print("values",history1.values())

test_loss, test_mse, test_r2 = model1.evaluate(X_test_floatNscaled, y_test, verbose=2)
print(f"best epoch: {best_epoch}, epochs actually run: {used_epoch}")
print(f"train mse: {history1['mse'][best_epoch-1]}")

print(f"val mse: {history1['val_mse'][best_epoch-1]}")
print(f"val loss: {history1['val_loss'][best_epoch-1]}")
print(f"val r^2: {history1['val_r2'][best_epoch-1]}")


print(f"test mse: {test_mse}")
print(f"test r^2: {test_r2}")

#to do, kfcv on base nn

#to do, nn on PCA components

## to do, kfcv on PCA nn

## to do plot results


"""
null model test mse 2.6882696977848037
null model test r^2 58206    3.603655

527/527 - 1s - 2ms/step - loss: 2.6190 - mse: 2.6190 - r2: 0.0441
best epoch: 35, epochs actually run: 35
train mse: 2.5665078163146973
val   mse: 2.571014404296875
test mse: 2.619032382965088

"""