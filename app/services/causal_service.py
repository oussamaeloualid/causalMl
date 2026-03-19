import pandas as pd
from sklearn.linear_model import LogisticRegression


class SLearner:

    def __init__(self):
        self.model = LogisticRegression(max_iter=1000)

    def fit(self, X, T, Y):
        # añadir treatment como feature
        X_t = X.copy()
        X_t["treatment"] = T

        self.model.fit(X_t, Y)

    def predict_uplift(self, X):
        # copiar dataset
        X_treated = X.copy()
        X_control = X.copy()

        # simular treatment = 1 y 0
        X_treated["treatment"] = 1
        X_control["treatment"] = 0

        # predecir probabilidades
        p_treated = self.model.predict_proba(X_treated)[:, 1]
        p_control = self.model.predict_proba(X_control)[:, 1]

        uplift = p_treated - p_control

        return uplift


def train_s_learner(data):
    X = data["X"]
    T = data["T"]
    Y = data["Y"]

    model = SLearner()
    model.fit(X, T, Y)

    return model


def compute_uplift(model, X):
    uplift = model.predict_uplift(X)

    # devolver media como ejemplo
    avg_uplift = float(uplift.mean())

    return avg_uplift