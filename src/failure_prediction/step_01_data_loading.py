import pandas as pd

from failure_prediction.step_00_config import DATA_DIR, SENSORS_DIR


def load_target() -> pd.DataFrame:
    """
    Lê o arquivo target e cria a coluna binária falha.

    Saida:
    - timestamp
    - falha -> 0 ou 1
    - target_iALL_PS -> NORMAL ou ANORMAL
    """
    target = pd.read_csv(DATA_DIR / "target_iALL_PS.csv", parse_dates=["timestamp"])
    target["falha"] = target["target_iALL_PS"].map({"NORMAL": 0, "ANORMAL": 1})
    return target[["timestamp", "falha", "target_iALL_PS"]]


def load_sensors() -> pd.DataFrame:
    """
    Lê todos os arquivos de sensores.

    Cada sensor vira uma coluna e o timestamp é usado como índice
    para permitir a junção com o target depois.
    """
    frames = []

    for sensor_file in sorted(SENSORS_DIR.glob("*.csv")):
        sensor_df = pd.read_csv(sensor_file, parse_dates=["timestamp"])
        sensor_df = sensor_df.set_index("timestamp")
        frames.append(sensor_df)

    sensors = pd.concat(frames, axis=1).sort_index()
    return sensors


def build_dataset() -> pd.DataFrame:
    """
    Junta sensores e target pelo timestamp.

    O how='inner' faz a interseção entre os timestamps,
    mantendo apenas registros que existem nos dois lados.
    """
    target = load_target().set_index("timestamp")
    sensors = load_sensors()
    df = sensors.join(target, how="inner").reset_index()
    return df
