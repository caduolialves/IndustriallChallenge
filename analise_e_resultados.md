# Analise e Resultados


## 1. Objetivo



O objetivo do projeto foi desenvolver um modelo preditivo capaz de identificar falhas em um equipamento industrial a partir das leituras dos sensores da planta.



O target original foi convertido para classificação binaria:

- `NORMAL` = 0

- `ANORMAL` = 1



## 2. Abordagem escolhida



A solução final foi feita com regressão logística, mantendo um pipeline simples, modular e fácil de explicar.



A proposta priorizou:

- organização do fluxo de dados

- tratamento consistente de valores faltantes

- interpretabilidade do processo

- geração de artefatos finais para analise



## 3. Preparação dos dados



As principais etapas de preparação foram:

1. leitura do arquivo de target

2. leitura dos 52 arquivos de sensores

3. junção dos dados pelo campo `timestamp`

4. conversão do target para 0 e 1

5. divisão estratificada entre treino e teste

6. remoção de sensores totalmente vazios

7. preenchimento dos faltantes com a mediana do treino

8. padronização das variáveis antes do treino



Observação importante:

- o sensor `TAG_iALL_PS_15` foi removido porque estava totalmente vazio



## 4. Analise exploratória



Resumo do dataset atual:

- total de linhas: `220.320`

- total de colunas: `55`

- total de sensores: `52`

- valores faltantes: `344.574`

- classe `NORMAL`: `205.836`

- classe `ANORMAL`: `14.484`

- percentual de falha: `6,57%`



Principais interpretações:

- a base é desbalanceada, com predomínio forte da classe `NORMAL`

- existe volume suficiente para treino e teste com boa representatividade

- os faltantes são relevantes e justificam o pre-processamento

- pelo menos um sensor precisou ser removido por falta total de informação



Top correlações absolutas com o target:

- `TAG_iALL_PS_50`: `0,6161`

- `TAG_iALL_PS_12`: `0,4723`

- `TAG_iALL_PS_11`: `0,3004`

- `TAG_iALL_PS_48`: `0,2994`

- `TAG_iALL_PS_10`: `0,2725`

- `TAG_iALL_PS_13`: `0,2693`

- `TAG_iALL_PS_04`: `0,2160`

- `TAG_iALL_PS_28`: `0,1808`

- `TAG_iALL_PS_40`: `0,1414`

- `TAG_iALL_PS_00`: `0,1407`



## 5. Métricas utilizadas



As métricas adotadas foram:

- `accuracy`: percentual total de acertos

- `precision`: entre as falhas previstas, quantas eram falhas reais

- `recall`: entre as falhas reais, quantas o modelo encontrou

- `f1-score`: equilíbrio entre precision e recall

- `roc_auc`: capacidade geral de separação entre as classes



Como a base e desbalanceada, `accuracy` sozinha não seria suficiente. Por isso, precision, recall, f1-score e roc auc foram considerados em conjunto.



## 6. Apresentação resumida dos resultados



O modelo final de regressão logística apresentou desempenho consistente mesmo em uma base desbalanceada, por isso a avaliação priorizou métricas que representam melhor a detecção da classe de falha.



Métricas principais do modelo:

- `accuracy`: `0,9894`

- `precision`: `0,9132`

- `recall`: `0,9261`

- `f1-score`: `0,9196`

- `roc_auc`: `0,9938`



Síntese dos resultados:

- `accuracy` alta mostra forte desempenho global, mas foi analisada com cautela por causa do desbalanceamento entre classes

- `precision` acima de `91%` indica baixa proporção de alarmes falsos entre as falhas previstas

- `recall` acima de `92%` mostra que o modelo conseguiu identificar a maior parte das falhas reais

- `f1-score` alto confirma bom equilíbrio entre detectar falhas e evitar alertas incorretos

- `roc_auc` próximo de `1` reforça excelente capacidade de separar registros normais e anormais



Principais insights derivados da análise:

- a combinação de `precision` e `recall` mostra que o modelo não depende apenas de acertos na classe majoritária, mas também responde bem ao objetivo central de detectar falhas

- a matriz de confusão confirma que os erros ficaram relativamente baixos tanto para falsos positivos quanto para falsos negativos

- a análise exploratória mostrou que sensores como `TAG_iALL_PS_50` e `TAG_iALL_PS_12` possuem relação mais forte com o target, sugerindo maior relevância para o comportamento de falha

- o tratamento dos valores faltantes foi essencial, pois a base apresentava volume relevante de ausências e um sensor totalmente vazio

- o resultado final indica que uma abordagem simples e interpretável foi suficiente para gerar um modelo robusto para manutenção preditiva



## 7. Matriz de confusão



Valores observados:

- verdadeiro negativo: `40.912`

- falso positivo: `255`

- falso negativo: `214`

- verdadeiro positivo: `2.683`



Interpretação:

- o modelo acertou a grande maioria dos casos normais

- o numero de alarmes falsos ficou baixo

- o numero de falhas não detectadas também ficou relativamente baixo

- para um problema de manutenção preditiva, esse equilíbrio e importante porque reduz perda de falhas reais sem gerar excesso de alarmes



## 8. Gráficos gerados



### 8.1 Distribuição do target



Arquivo: `resultados/distribuicao_target.png`



O que mostra:

- a quantidade de registros `NORMAL`

- a quantidade de registros `ANORMAL`



O que agrega:

- deixa evidente o desbalanceamento da base

- ajuda a justificar o uso de divisão estratificada e a leitura de métricas além da accuracy



### 8.2 Top correlações com o target



Arquivo: `resultados/top_correlacoes_target.png`



O que mostra:

- os sensores com maior correlação absoluta com a variável `falha`



O que agrega:

- destaca rapidamente quais sensores parecem carregar mais sinal preditivo

- ajuda a interpretar o comportamento do processo de forma mais intuitiva

- serve como apoio para apresentação técnica e de negócio



### 8.3 Faltantes por sensor



Arquivo: `resultados/faltantes_por_sensor.png`



O que mostra:

- os sensores com maior quantidade de valores faltantes



O que agrega:

- explica visualmente a necessidade do pre-processamento

- evidencia sensores com pior qualidade de dados

- ajuda a discutir robustez da base e possíveis limitações de coleta



### 8.4 Matriz de confusão



Arquivo: `resultados/matriz_confusao_logistica.png`



O que mostra:

- distribuição dos acertos e erros por classe real e prevista



O que agrega:

- facilita a explicação do comportamento do modelo

- mostra de forma direta onde estão os falsos positivos e falsos negativos



## 9. Modelo salvo



O pipeline treinado e salvo em:

- `models/modelo_logistica.joblib`



Isso permite reutilizar o modelo depois sem repetir o treinamento completo.



## 10. Conclusão



A solução final apresentou desempenho elevado e boa capacidade de generalização, com destaque para `precision`, `recall`, `f1-score` e `roc_auc`, métricas mais adequadas para avaliar a detecção de falhas em uma base desbalanceada.



Em termos práticos, a análise indica que o modelo consegue identificar a maior parte das ocorrências anormais, mantendo baixo volume de alarmes incorretos. Além disso, os resultados mostram que um pipeline simples, bem estruturado e com tratamento adequado dos faltantes já foi suficiente para entregar uma solução eficaz, interpretável e útil para o contexto de manutenção preditiva.
