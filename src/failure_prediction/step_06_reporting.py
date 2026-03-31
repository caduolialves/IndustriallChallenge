import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from joblib import dump
from sklearn.pipeline import Pipeline

from .step_00_config import MODELS_DIR, RESULTS_DIR


def save_confusion_matrix_plot(confusion_df: pd.DataFrame) -> None:
    """
    Salva um grafico da matriz de confusao.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(confusion_df.values, cmap="Oranges")

    ax.set_xticks([0, 1], ["Predito: Normal", "Predito: Anormal"])
    ax.set_yticks([0, 1], ["Real: Normal", "Real: Anormal"])
    ax.set_title("Matriz de Confusao - Regressao Logistica")

    for i in range(confusion_df.shape[0]):
        for j in range(confusion_df.shape[1]):
            ax.text(j, i, f"{confusion_df.iloc[i, j]}", ha="center", va="center", color="black")

    fig.colorbar(image, ax=ax)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "matriz_confusao_logistica.png", dpi=150)
    plt.close()


def save_target_distribution_plot(summary: dict) -> None:
    """
    Salva um grafico com a distribuicao das classes do target.
    """
    labels = ["Normal", "Anormal"]
    values = [summary["normal"], summary["anormal"]]
    colors = ["steelblue", "tomato"]

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(labels, values, color=colors, width=0.6)

    ax.set_title("Distribuicao do Target", fontsize=15, weight="bold")
    ax.set_ylabel("Quantidade de registros", fontsize=11)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    total = sum(values)
    for bar, value in zip(bars, values):
        percentage = (value / total) * 100 if total else 0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:,}\n({percentage:.1f}%)".replace(",", "."),
            ha="center",
            va="bottom",
            fontsize=10,
            weight="bold",
        )

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "distribuicao_target.png", dpi=180, bbox_inches="tight")
    plt.close()


def save_top_correlations_plot(summary: dict) -> None:
    """
    Salva um gráfico com as features mais correlacionadas com o target.
    """
    correlations = summary["top_correlacoes"].sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(11, 7))
    bars = ax.barh(correlations.index, correlations.values, color="darkorange")

    ax.set_title("Features com Maior Correlacao com o Target", fontsize=15, weight="bold")
    ax.set_xlabel("Correlacao absoluta com falha", fontsize=11)
    ax.set_ylabel("Sensor", fontsize=11)
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    for bar, value in zip(bars, correlations.values):
        ax.text(
            value + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            ha="left",
            fontsize=10,
            weight="bold",
        )

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "top_correlacoes_target.png", dpi=180, bbox_inches="tight")
    plt.close()


def save_missing_values_plot(summary: dict, top_n: int = 15) -> None:
    """
    Salva um gráfico com os sensores com mais valores faltantes.
    """
    missing_counts = summary["faltantes_por_sensor"]
    missing_counts = missing_counts[missing_counts > 0].head(top_n).sort_values(ascending=True)

    if missing_counts.empty:
        return

    fig, ax = plt.subplots(figsize=(11, 8))
    bars = ax.barh(missing_counts.index, missing_counts.values, color="slategray")

    ax.set_title("Sensores com Mais Valores Faltantes", fontsize=15, weight="bold")
    ax.set_xlabel("Quantidade de valores faltantes", fontsize=11)
    ax.set_ylabel("Sensor", fontsize=11)
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    for bar, value in zip(bars, missing_counts.values):
        ax.text(
            value,
            bar.get_y() + bar.get_height() / 2,
            f" {int(value):,}".replace(",", "."),
            va="center",
            ha="left",
            fontsize=10,
            weight="bold",
        )

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "faltantes_por_sensor.png", dpi=180, bbox_inches="tight")
    plt.close()


def save_model(model: Pipeline) -> None:
    """
    Salva o pipeline treinado para reutilização.
    """
    MODELS_DIR.mkdir(exist_ok=True)
    dump(model, MODELS_DIR / "modelo_logistica.joblib")


def save_logistic_results(
    model: Pipeline,
    df: pd.DataFrame,
    summary: dict,
    metrics: dict,
    confusion_df: pd.DataFrame,
    coefficients_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    sensores_removidos: list[str],
) -> None:
    """
    Salva em arquivo os principais resultados da regressao logistica.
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
        file.write("\nTOP CORRELACOES COM O TARGET\n")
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

    save_model(model)
    save_confusion_matrix_plot(confusion_df)
    save_target_distribution_plot(summary)
    save_top_correlations_plot(summary)
    save_missing_values_plot(summary)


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
