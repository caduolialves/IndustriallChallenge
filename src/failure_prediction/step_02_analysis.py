import pandas as pd


def describe_dataset(df: pd.DataFrame, top_n: int = 10) -> dict:
    """
    Gera um resumo inicial do dataframe para análise exploratória.

    O objetivo aqui e responder perguntas simples como:
    - quantas linhas existem?
    - quantos sensores existem?
    - quantos valores faltantes existem?
    - qual a proporção de falha?
    - quais sensores parecem ter maior relação com falha?
    """
    total_linhas = len(df)
    total_colunas = len(df.columns)
    total_sensores = total_colunas - 3
    faltantes = int(df.isna().sum().sum())
    faltantes_por_sensor = (
        df.drop(columns=["timestamp", "falha", "target_iALL_PS"])
        .isna()
        .sum()
        .sort_values(ascending=False)
    )

    distribuicao = df["falha"].value_counts().sort_index()
    percentual_falha = (distribuicao.get(1, 0) / total_linhas) * 100

    correlacoes = (
        df.drop(columns=["timestamp", "target_iALL_PS"])
        .corr(numeric_only=True)["falha"]
        .drop(labels=["falha"])
        .dropna()
        .abs()
        .sort_values(ascending=False)
        .head(top_n)
    )

    return {
        "total_linhas": total_linhas,
        "total_colunas": total_colunas,
        "total_sensores": total_sensores,
        "faltantes": faltantes,
        "faltantes_por_sensor": faltantes_por_sensor,
        "normal": int(distribuicao.get(0, 0)),
        "anormal": int(distribuicao.get(1, 0)),
        "percentual_falha": percentual_falha,
        "top_correlações": correlacoes,
    }
