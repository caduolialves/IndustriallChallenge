# Desafio de Predição de Falhas


Este projeto implementa um pipeline de classificação para prever falhas em um equipamento industrial a partir das leituras dos sensores da planta.



## Objetivo



Prever se o equipamento está em estado `NORMAL` ou `ANORMAL` com base nas leituras dos sensores.



## Abordagem adotada



A solução foi organizada em etapas modulares, com foco em:

- leitura e unificação dos dados

- analise exploratória inicial

- pre-processamento dos sensores

- treinamento de um modelo de regressão logística

- avaliação e geração de artefatos finais



O target original foi convertido para classificação binaria:

- `NORMAL` = 0

- `ANORMAL` = 1



## Estrutura do projeto



- `src/failure_prediction/step_00_config.py`: caminhos e configurações gerais

- `src/failure_prediction/step_01_data_loading.py`: leitura do target e dos sensores

- `src/failure_prediction/step_02_analysis.py`: resumo inicial do dataset e correlações com o target

- `src/failure_prediction/step_03_preprocessing.py`: separação treino/teste e tratamento dos faltantes

- `src/failure_prediction/step_04_models.py`: treinamento e predição com regressão logística

- `src/failure_prediction/step_05_evaluation.py`: métricas, matriz de confusão e tabelas auxiliares

- `src/failure_prediction/step_06_reporting.py`: salvamento de modelo, tabelas e gráficos

- `src/step_07_train_logistic_model.py`: fluxo principal de execução

- `notebooks/`: notebooks explicativos por etapa

- `dados/`: arquivos de entrada

- `resultados/`: artefatos de análise e avaliação

- `models/`: modelo treinado salvo



## Fluxo do pipeline



1. Leitura do arquivo de target.

2. Leitura dos arquivos de sensores.

3. Juncao de tudo pelo `timestamp`.

4. Conversão do target em variável binaria.

5. Analise exploratória inicial do dataset.

6. Separação entre features, alvo e timestamps.

7. Divisão estratificada entre treino e teste.

8. Remoção de sensores totalmente vazios.

9. Preenchimento dos valores faltantes com a mediana do treino.

10. Padronização dos sensores.

11. Treinamento da regressão logística.

12. Geração de previsões e métricas.

13. Salvamento do modelo, dos CSVs e dos gráficos finais.



## Como executar



Instale as dependências:



```bash

pip install -r requirements.txt

```



Execute o pipeline principal:



```bash

python src/step_07_train_logistic_model.py

```



## Saídas geradas



Ao final da execução, o projeto gera:

- arquivos tabulares em `resultados/`

- gráficos em `resultados/`

- modelo treinado em `models/`



## Documentação complementar



Os resultados, interpretações e observações analíticas estão descritos em `analise_e_resultados.md`.