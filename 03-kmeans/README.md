# K-Means - Agrupamento do Iris

## Sobre o projeto

Este projeto aplica K-Means ao dataset Iris e compara uma implementação própria com o `KMeans` do scikit-learn. Os experimentos avaliam dados brutos e normalizados por Min-Max, variando K de 1 a 6.

O objetivo é entender o algoritmo por dentro e comparar qualidade, tempo e memória. O projeto também gera gráficos do método do cotovelo, silhouette, PCA 2D e matrizes de contingência.

## Arquivos esperados nesta pasta

| Arquivo | Função |
| --- | --- |
| `kmeans_hard.py` | Implementação manual do K-Means |
| `kmeans_sk.py` | Implementação com scikit-learn |
| `comparacao.py` | Comparação consolidada de K, cenários e recursos |
| `Relatorio_Kmeans_Diego_Gustavo.pdf` | Relatório de descrição e comparação entre as implementações |

## Como o K-Means funciona

1. Seleciona K centróides iniciais.
2. Associa cada ponto ao centróide mais próximo.
3. Recalcula os centróides pela média dos pontos do grupo.
4. Repete até a convergência ou o limite de iterações.

No K-Means manual, os centróides são escolhidos aleatoriamente com `random.sample()`. A classe `KMeans` guarda os centróides e os rótulos de cada amostra.

## Implementação manual

`kmeans_hard.py` contém:

* classe `KMeans`;
* distância euclidiana;
* cálculo de WCSS/inércia;
* silhouette, ARI e NMI;
* método do cotovelo;
* gráfico de silhouette;
* visualização PCA 2D;
* matrizes de contingência;
* medição de tempo e memória.

Ao executar diretamente, o script testa K = 1 a 6 em dados brutos e normalizados.

## Implementação com scikit-learn

`kmeans_sk.py` usa `SklearnKMeans` com inicialização aleatória, uma inicialização e algoritmo Lloyd. O script fornece as mesmas análises da versão manual e permite comparar o resultado.

## Script comparativo

`comparacao.py`:

* executa três repetições para cada K e cenário;
* calcula médias de WCSS, silhouette, ARI, NMI, tempo e memória;
* gera gráficos de tempo e memória;
* compara WCSS relativo e silhouette;
* alinha clusters com as espécies reais por atribuição ótima;
* gera matrizes de contingência para K = 3;
* imprime uma tabela comparativa.

`teste.py` é uma versão adicional da análise comparativa. Ela gera gráficos mais detalhados sobre acertos por espécie e tipos de erros em K = 3.

## Dependências

```text
numpy
pandas
matplotlib
scikit-learn
scipy

```

## Criando o ambiente virtual

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib scikit-learn scipy

```

No Linux ou macOS:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib scikit-learn scipy

```

## Execução

Versão manual:

```bash
python kmeans_hard.py

```

Versão com scikit-learn:

```bash
python kmeans_sk.py

```

Comparação completa:

```bash
python comparacao.py

```

Análise adicional:

```bash
python teste.py

```

## Métricas e gráficos

* **WCSS/Inércia:** soma das distâncias quadradas aos centróides.
* **Silhouette:** separação entre clusters.
* **ARI:** concordância com classes reais, ajustada por acaso.
* **NMI:** informação compartilhada com classes reais.
* **PCA 2D:** visualização dos grupos em duas dimensões.
* **Matriz de contingência:** relaciona clusters com espécies reais.

## Resultados esperados

K = 3 representa a quantidade real de espécies no Iris. Os resultados mostram que:

* setosa costuma formar um grupo bastante separado;
* versicolor e virginica apresentam sobreposição;
* a normalização pode mudar a estrutura dos grupos;
* o método do cotovelo ajuda a identificar a redução de ganho ao aumentar K;
* a versão manual tende a consumir menos memória, mas a versão scikit-learn tende a ser mais rápida.

Os valores exatos dependem da semente, da quantidade de repetições e da máquina.

## Observações

* Os experimentos usam `random_state=77` na versão manual e no scikit-learn.
* A normalização Min-Max transforma cada atributo para o intervalo [0, 1].
* O agrupamento não usa os rótulos durante o treinamento.
* Os rótulos reais são usados apenas para avaliação externa.