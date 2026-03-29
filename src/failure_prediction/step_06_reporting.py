import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .step_00_config import RESULTS_DIR


def save_confusion_matrix_plot(confusion_df: pd.DataFrame) -> None:
    """
    Salva um gráfico da matriz de confusão.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(confusion_df.values, cmap="Oranges")

    ax.set_xticks([0, 1], ["Predito: Normal", "Predito: Anormal"])
    ax.set_yticks([0, 1], ["Real: Normal", "Real: Anormal"])
    ax.set_title("Matriz de Confusão - Regressão Logística")

    for i in range(confusion_df.shape[0]):
        for j in range(confusion_df.shape[1]):
            ax.text(j, i, f"{confusion_df.iloc[i, j]}", ha="center", va="center", color="black")

    fig.colorbar(image, ax=ax)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "matriz_confusao_logistica.png", dpi=150)
    plt.close()


def save_coefficients_plot(coefficients_df: pd.DataFrame, top_n: int = 10) -> None:
    """
    Salva um gráfico com os sensores mais influentes no modelo.
    """
    top_coefficients = coefficients_df.copy()
    top_coefficients["coeficiente_absoluto"] = top_coefficients["coeficiente"].abs()
    top_coefficients = top_coefficients.head(top_n).sort_values("coeficiente")

    colors = ["tomato" if value < 0 else "steelblue" for value in top_coefficients["coeficiente"]]

    plt.figure(figsize=(10, 6))
    plt.barh(top_coefficients["sensor"], top_coefficients["coeficiente"], color=colors)
    plt.title("Sensores Mais Influentes na Regressao Logistica")
    plt.xlabel("Coeficiente")
    plt.ylabel("Sensor")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "coeficientes_logistica.png", dpi=150)
    plt.close()


def save_predictions_plot(predictions_df: pd.DataFrame) -> None:
    """
    Salva um gráfico com a distribuição dos scores previstos.
    """
    plt.figure(figsize=(10, 6))
    plt.hist(
        predictions_df.loc[predictions_df["target_real"] == 0, "score_predito"],
        bins=30,
        alpha=0.6,
        label="Real: Normal",
        color="steelblue",
    )
    plt.hist(
        predictions_df.loc[predictions_df["target_real"] == 1, "score_predito"],
        bins=30,
        alpha=0.6,
        label="Real: Anormal",
        color="tomato",
    )
    plt.title("Distribuição dos Scores Preditos")
    plt.xlabel("Probabilidade prevista de falha")
    plt.ylabel("Quantidade de amostras")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "predicoes_logistica.png", dpi=150)
    plt.close()


def save_logistic_results(summary: dict, metrics: dict, confusion_df: pd.DataFrame, coefficients_df: pd.DataFrame, predictions_df: pd.DataFrame, sensores_removidos: list[str]) -> None:
    """
    Salva em arquivo os principais resultados da regressão logística.
    """
    RESULTS_DIR.mkdir(exist_ok=True)

    with (RESULTS_DIR / "metricas_logistica.txt").open("w", encoding="utf-8") as file:
        file.write("RESUMO DO DATASET\n")
        file.write(f"Linhas: {summary['total_linhas']}\n")
        file.write(f"Colunas: {summary['total_colunas']}\n")
        file.write(f"Sensores: {summary['total_sensores']}\n")
        file.write(f"Valores faltantes: {summary['faltantes']}\n")
        file.write(f"Normal: {summary['normal']}\n")
        file.write(f"Anormal: {summary['anormal']}\n")
        file.write(f"Percentual de falha: {summary['percentual_falha']:.2f}%\n")
        file.write("\nTOP CORRELAÇÕES COM O TARGET\n")
        for sensor, corr in summary["top_correlacoes"].items():
            file.write(f"{sensor}: {corr:.4f}\n")
        file.write("\nSENSORES REMOVIDOS POR ESTAREM VAZIOS\n")
        if sensores_removidos:
            for sensor in sensores_removidos:
                file.write(f"{sensor}\n")
        else:
            file.write("Nenhum\n")
        file.write("\nMETRICAS DO MODELO\n")
        file.write(f"Acuracia: {metrics['accuracy']:.4f}\n")
        file.write(f"Precisao: {metrics['precision']:.4f}\n")
        file.write(f"Recall: {metrics['recall']:.4f}\n")
        file.write(f"F1-score: {metrics['f1_score']:.4f}\n")
        file.write(f"ROC AUC: {metrics['roc_auc']:.4f}\n")

    confusion_df.to_csv(RESULTS_DIR / "matriz_confusao_logistica.csv")
    coefficients_df.to_csv(RESULTS_DIR / "coeficientes_logistica.csv", index=False)
    predictions_df.to_csv(RESULTS_DIR / "predicoes_logistica.csv", index=False)

    save_confusion_matrix_plot(confusion_df)
    save_coefficients_plot(coefficients_df)
    save_predictions_plot(predictions_df)

def print_logistic_summary(summary: dict, metrics: dict, coefficients_df: pd.DataFrame, sensores_removidos: list[str]) -> None:
    """
    Mostra um resumo direto no terminal para leitura rapida.
    """
    print("\nResumo do dataset")
    print(f"Linhas: {summary['total_linhas']}")
    print(f"Sensores: {summary['total_sensores']}")
    print(f"Valores faltantes: {summary['faltantes']}")
    print(f"Percentual de falha: {summary['percentual_falha']:.2f}%")

    print("\nTop 5 sensores mais relacionados com falha")
    for sensor, corr in summary["top_correlacoes"].head(5).items():
        print(f"- {sensor}: {corr:.4f}")

    print("\nMetricas da regressao logistica")
    print(f"- Acuracia: {metrics['accuracy']:.4f}")
    print(f"- Precisao: {metrics['precision']:.4f}")
    print(f"- Recall: {metrics['recall']:.4f}")
    print(f"- F1-score: {metrics['f1_score']:.4f}")
    print(f"- ROC AUC: {metrics['roc_auc']:.4f}")

    print("\nTop 5 coeficientes do modelo")
    for _, row in coefficients_df.head(5).iterrows():
        print(f"- {row['sensor']}: {row['coeficiente']:.6f}")

    print("\nSensores removidos por estarem vazios")
    if sensores_removidos:
        for sensor in sensores_removidos:
            print(f"- {sensor}")
    else:
        print("- Nenhum")
