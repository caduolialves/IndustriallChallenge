import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def calculate_metrics(model_name: str, y_true: pd.Series, y_score: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calcula as métricas principais de classificação.

    Essas métricas ajudam a responder:
    - o modelo acerta bastante?
    - quando ele diz que é falha, costuma estar certo?
    - ele encontra a maior parte das falhas reais?
    """
    return {
        "modelo": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score) if y_true.nunique() > 1 else float("nan"),
    }


def build_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    """
    Monta a matriz de confusão em formato de DataFrame.

    Linhas = classe real
    Colunas = classe predita
    """
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return pd.DataFrame(matrix, index=["real_0", "real_1"], columns=["pred_0", "pred_1"])


def build_predictions_dataframe(timestamps: pd.Series, y_true: pd.Series, y_score: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """
    Cria um DataFrame com as previsões do conjunto de teste.
    """
    return pd.DataFrame(
        {
            "timestamp": timestamps.values,
            "target_real": y_true.values,
            "score_predito": y_score,
            "classe_predita": y_pred,
        }
    )


def build_coefficients_dataframe(feature_names: list[str], coefficients: np.ndarray) -> pd.DataFrame:
    """
    Organiza os coeficientes do modelo em uma tabela.

    O valor absoluto mostra quais sensores mais influenciam a previsão.
    """
    coefficients_df = pd.DataFrame(
        {
            "sensor": feature_names,
            "coeficiente": coefficients,
            "coeficiente_absoluto": np.abs(coefficients),
        }
    )
    return coefficients_df.sort_values("coeficiente_absoluto", ascending=False).drop(columns=["coeficiente_absoluto"])
