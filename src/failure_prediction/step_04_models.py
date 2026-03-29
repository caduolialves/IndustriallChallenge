import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .step_00_config import RANDOM_STATE


def train_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """
    Treina a regressão logística, que é o modelo principal.

    O StandardScaler ajuda a deixar os sensores em escala comparável,
    o que costuma melhorar o comportamento do modelo logístico.
    """
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    model.fit(X_train, y_train)
    return model


def predict_logistic_regression(model: Pipeline, X_test: pd.DataFrame):
    """
    Gera score de probabilidade e classe final para a regressão logística.
    """
    y_score = model.predict_proba(X_test)[:, 1]
    y_pred = (y_score >= 0.5).astype(int)
    return y_score, y_pred
