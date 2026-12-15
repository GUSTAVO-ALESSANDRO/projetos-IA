# KNN - Classificação do Iris

## Sobre o projeto

Este projeto compara o K-Nearest Neighbors implementado do zero com o `KNeighborsClassifier` do scikit-learn. A classificação usa o dataset Iris, dividido em treino e teste, com dados brutos e dados normalizados por Min-Max.

O experimento testa K = 1, 3, 5 e 7, mede acurácia, precisão, recall, tempo e memória e gera gráficos comparativos.

## Arquivos esperados nesta pasta

| Arquivo | Função |
| --- | --- |
| `knn_hard.py` | Implementação manual do KNN |
| `knn_sk.py` | Implementação com `KNeighborsClassifier` |
| `comparacao.py` | Executa três repetições por cenário e gera os gráficos |
| `Relatorio_KNN_Diego_Gustavo.pdf` | Relatório de descrição e comparação entre as implementações |
| `Slide_KNN_Diego_Gustavo_E_Link_Video.pdf` | Slide para a apresentação da implementação e suas comparações |

## Como o KNN funciona

1. O treino apenas armazena as amostras e seus rótulos.
2. Para cada amostra de teste, o algoritmo calcula a distância euclidiana até todos os exemplos de treino.
3. Os vizinhos são ordenados pela distância.
4. Os K mais próximos votam.
5. A classe com mais votos vence.
6. Em empate, o KNN manual escolhe a primeira classe empatada na lista de proximidade.

## Implementação manual

`knn_hard.py` define a classe `Knn`. O método `train()` guarda os dados e `predict()` chama `prever_uma_amostra()` para cada entrada. A distância euclidiana é calculada com listas nativas do Python.

Quando executado diretamente, o script:

* exibe as primeiras linhas do Iris;
* mostra a divisão 70/30;
* compara dados brutos e normalizados;
* testa K = 1, 3, 5 e 7;
* imprime acurácia, precisão, recall, tempo, memória e matriz de confusão.

## Implementação com scikit-learn

`knn_sk.py` usa `KNeighborsClassifier(n_neighbors=k, metric='euclidean')`. A execução isolada apresenta os mesmos cenários e métricas da versão manual, facilitando a comparação.

## Script comparativo

`comparacao.py` importa as funções dos dois scripts, executa três repetições por combinação de K e tipo de dados, calcula médias e gera:

* gráfico de tempo em escala logarítmica;
* gráfico de memória pico;
* gráfico do impacto da normalização;
* matriz de confusão para K = 5 normalizado;
* tabela comparativa final no terminal.

Os gráficos são salvos em PNG no diretório atual.

## Dependências

```text
numpy
pandas
matplotlib
scikit-learn

```

## Criando o ambiente virtual

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib scikit-learn

```

No Linux ou macOS:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib scikit-learn

```

## Execução

Executar a versão manual:

```bash
python knn_hard.py

```

Executar a versão do scikit-learn:

```bash
python knn_sk.py

```

Executar a comparação completa:

```bash
python comparacao.py

```

## Resultados observados

Os gráficos existentes mostram que:

* a normalização Min-Max pode alterar a importância relativa dos atributos;
* os dados brutos obtiveram acurácias de aproximadamente 93,33%, 95,56%, 97,78% e 95,56% para K = 1, 3, 5 e 7, respectivamente;
* os dados normalizados ficaram aproximadamente em 93,33% em todos os valores testados;
* a versão manual costuma usar menos memória no experimento, mas leva mais tempo;
* o scikit-learn costuma ser mais rápido, embora consuma mais memória;
* para K = 5 normalizado, a matriz de confusão mostra 15 setosas corretas, 15 versicolores corretas e 12 virgínicas corretas, com 3 virgínicas previstas como versicolor.

Esses números são referentes ao conjunto de resultados observado e podem variar com a máquina e a versão das bibliotecas.

## Principais métricas

* **Acurácia:** proporção de previsões corretas.
* **Precisão:** qualidade das previsões positivas para cada classe.
* **Recall:** capacidade de encontrar todas as amostras de uma classe.
* **Tempo:** medido com `time.perf_counter()`.
* **Memória:** pico observado com `tracemalloc`.

## Observações

* A divisão usa `random_state=42` e estratificação.
* O Min-Max Scaler é ajustado apenas no treino.
* Os tempos variam bastante entre máquinas.
* O KNN manual não usa estrutura de indexação; a busca percorre todo o conjunto de treino.