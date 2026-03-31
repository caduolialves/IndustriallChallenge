from failure_prediction.step_01_data_loading import build_dataset
from failure_prediction.step_02_analysis import describe_dataset
from failure_prediction.step_03_preprocessing import clean_missing_values, split_features_target, train_test_split_data
from failure_prediction.step_04_models import predict_logistic_regression, train_logistic_regression
from failure_prediction.step_05_evaluation import build_coefficients_dataframe, build_confusion_matrix, build_predictions_dataframe, calculate_metrics
from failure_prediction.step_06_reporting import print_logistic_summary, save_logistic_results


def main() -> None:
    """
    Fluxo principal da regressão logística.

    Ordem das etapas:
    1. monta o dataset
    2. faz análise inicial
    3. separa treino e teste
    4. limpa valores faltantes
    5. treina o modelo
    6. avalia o modelo
    7. salva e mostra os resultados
    """
    df = build_dataset()
    summary = describe_dataset(df)

    X, y, timestamps = split_features_target(df)
    X_train, X_test, y_train, y_test, ts_train, ts_test = train_test_split_data(X, y, timestamps)
    X_train, X_test, feature_names, sensores_removidos = clean_missing_values(X_train, X_test)

    model = train_logistic_regression(X_train, y_train)
    y_score, y_pred = predict_logistic_regression(model, X_test)

    metrics = calculate_metrics("Regressao Logistica", y_test, y_score, y_pred)
    confusion_df = build_confusion_matrix(y_test, y_pred)
    coefficients = model.named_steps["model"].coef_[0]
    coefficients_df = build_coefficients_dataframe(feature_names, coefficients)
    predictions_df = build_predictions_dataframe(ts_test, y_test, y_score, y_pred)

    save_logistic_results(
        model=model,
        df=df,
        summary=summary,
        metrics=metrics,
        confusion_df=confusion_df,
        coefficients_df=coefficients_df,
        predictions_df=predictions_df,
        sensores_removidos=sensores_removidos,
    )
    print_logistic_summary(summary, metrics, coefficients_df, sensores_removidos)


if __name__ == "__main__":
    main()
