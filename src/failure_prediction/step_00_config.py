from pathlib import Path

# Este arquivo centraliza caminhos e configuracoes gerais do projeto.
# Assim, se algum caminho mudar, basta alterar aqui uma unica vez.
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dados"
SENSORS_DIR = DATA_DIR / "sensores"
RESULTS_DIR = BASE_DIR / "resultados"
MODELS_DIR = BASE_DIR / "models"

# Seed usada para que treino e teste sejam sempre reproduziveis.
RANDOM_STATE = 42

# Define que 20% dos dados ficam para teste.
TEST_SIZE = 0.2
