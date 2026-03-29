# Desafio de Predição de Falhas


Este projeto entrega uma solução final simples, organizada e fácil de explicar para prever falhas em um equipamento industrial a partir dos sensores da planta.



A versão escolhida foi **regressão logística com preenchimento de valores faltantes pela mediana**, porque:



- o target e binário: `NORMAL` ou `ANORMAL`

- a regressão logística e mais adequada para classificação

- entre as alternativas testadas, foi a que apresentou melhor equilíbrio entre interpretabilidade e desempenho



## Objetivo



Prever se o equipamento estará em estado `NORMAL` ou `ANORMAL` com base nas leituras dos sensores.



## Ordem de leitura sugerida



- `step_00_config.py`: caminhos e configurações gerais

- `step_01_data_loading.py`: leitura do target e dos sensores

- `step_02_analysis.py`: resumo do dataset e correlações

- `step_03_preprocessing.py`: treino/teste e tratamento dos faltantes com mediana

- `step_04_models.py`: regressão logística

- `step_05_evaluation.py`: métricas e tabelas de avaliação

- `step_06_reporting.py`: salvamento de resultados e gráficos

- `step_07_train_logistic_model.py`: fluxo principal do projeto



## Fluxo do pipeline



1. Lê o arquivo de target e os 52 sensores.

2. Junta tudo pelo `timestamp`.

3. Converte o target em variável binaria:

   - `NORMAL` = 0

   - `ANORMAL` = 1

4. Faz divisão estratificada entre treino e teste.

5. Remove sensores totalmente vazios.

6. Preenche os demais valores faltantes com a mediana calculada no treino.

7. Treina a regressão logística com padronização dos sensores.

8. Avalia o modelo e salva tabelas e gráficos.



## Resultados finais



- acurácia: `0.9894`

- precisão: `0.9132`

- recall: `0.9261`

- F1-score: `0.9196`

- ROC AUC: `0.9938`



## Como interpretar os resultados



### Matriz de confusão



A matriz de confusão mostra quantas previsões caíram em cada caso:



- verdadeiro negativo: o modelo previu `NORMAL` e realmente era `NORMAL`

- falso positivo: o modelo previu `ANORMAL`, mas era `NORMAL`

- falso negativo: o modelo previu `NORMAL`, mas era `ANORMAL`

- verdadeiro positivo: o modelo previu `ANORMAL` e realmente era `ANORMAL`



No seu resultado:



- verdadeiros negativos: `40912`

- falsos positivos: `255`

- falsos negativos: `214`

- verdadeiros positivos: `2683`



Em manutenção preditiva, o mais importante e reduzir **falsos negativos**, porque eles representam falhas reais que o modelo deixou passar.



### Coeficientes



Os coeficientes mostram quais sensores mais influenciam a decisão do modelo.



- coeficiente positivo: empurra a previsão mais para `ANORMAL`

- coeficiente negativo: empurra a previsão mais para `NORMAL`

- quanto maior o valor absoluto, maior a influência



### Predições



O gráfico de predições mostra a distribuição dos scores previstos de falha.



- se os scores das amostras `NORMAL` ficam mais perto de 0

- e os scores das amostras `ANORMAL` ficam mais perto de 1



Entao o modelo esta separando bem as classes.