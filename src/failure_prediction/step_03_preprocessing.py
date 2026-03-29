import pandas as pd
from sklearn.model_selection import train_test_split

from .step_00_config import RANDOM_STATE, TEST_SIZE


def split_features_target(df: pd.DataFrame):
    """
    Separa o dataset em:
    - X: sensores que entram no modelo
    - y: alvo que o modelo precisa prever
    - timestamps: guardado para analisar as previsões depois
    """
    X = df.drop(columns=["timestamp", "falha", "target_iALL_PS"])
    y = df["falha"]
    timestamps = df["timestamp"]
    return X, y, timestamps


def train_test_split_data(X: pd.DataFrame, y: pd.Series, timestamps: pd.Series):
    """
    Divide os dados em treino e teste.

    O stratify=y garante que a proporção entre classes
    fique parecida nos dois conjuntos.
    """
    return train_test_split(
        X,
        y,
        timestamps,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def clean_missing_values(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    Trata valores faltantes de forma simples.

    Etapas:
    1. Calcula a mediana de cada sensor usando apenas treino
    2. Remove sensores totalmente vazios
    3. Preenche NaN com a mediana do treino
    """
    medianas_treino = X_train.median()
    colunas_validas = medianas_treino[medianas_treino.notna()].index

    X_train_limpo = X_train[colunas_validas].fillna(medianas_treino[colunas_validas])
    X_test_limpo = X_test[colunas_validas].fillna(medianas_treino[colunas_validas])

    sensores_removidos = sorted(set(X_train.columns) - set(colunas_validas))

    return X_train_limpo, X_test_limpo, list(colunas_validas), sensores_removidos
