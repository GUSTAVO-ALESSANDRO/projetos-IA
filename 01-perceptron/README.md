# Perceptron - Classificação do Iris

## Sobre o projeto

Este projeto aplica um Perceptron desenvolvido do zero ao dataset Iris, o algoritmo usa soma ponderada, bias, função sigmoide e ajuste dos pesos por erro. Como o Iris possui três classes, o projeto usa três Perceptrons no esquema one-vs-rest: cada modelo aprende a separar uma classe das outras duas.

O script lê o Iris com scikit-learn, normaliza os quatro atributos, divide os dados em treino e teste, treina os modelos e calcula a acurácia, ele também gera gráficos do erro por época e das relações entre atributos.

## Arquivos esperados nesta pasta

| Arquivo | Função |
| --- | --- |
| `PerceptronIRIS.py` | Script principal com carregamento, normalização, treinamento, avaliação e gráficos |

## Como o algoritmo funciona

1. O Iris fornece 150 amostras, quatro atributos e três classes.
2. Os atributos são normalizados com média zero e desvio padrão unitário.
3. Os dados são embaralhados e separados em 70% para treino e 30% para teste.
4. Cada classe gera um problema binário: classe alvo = 1 e demais classes = 0.
5. Cada Perceptron calcula `z = soma(w_i * x_i) + bias`.
6. A sigmoide transforma z em uma probabilidade.
7. O erro atualiza pesos e bias com taxa de aprendizado.
8. Para prever, as três respostas são combinadas. Se apenas uma ativar, essa classe vence; casos sem ativação ou com múltiplas ativações usam o erro médio como critério de desempate.

## Dependências

O script usa bibliotecas externas para dados e gráficos:

```text
pandas
scikit-learn
matplotlib
seaborn

```

## Criando o ambiente virtual

No terminal, entre na pasta do projeto:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install pandas scikit-learn matplotlib seaborn

```

No Linux ou macOS:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install pandas scikit-learn matplotlib seaborn

```

## Execução

```bash
python PerceptronIRIS.py

```

O programa:

* imprime estatísticas e as primeiras linhas do Iris;
* mostra a quantidade de treino e teste;
* treina três Perceptrons com 200 épocas;
* imprime os pesos finais e bias;
* calcula a acurácia;
* faz previsões de exemplos fixos;
* abre três gráficos de erro por época;
* abre um scatterplot das pétalas;
* abre um pairplot com todas as relações entre atributos.

Feche cada janela gráfica para continuar a execução.

## Principais funções

| Função | Papel |
| --- | --- |
| `ler_dados_sklearn()` | Carrega e normaliza o Iris |
| `separar_dados_treino_e_teste()` | Divide os dados |
| `converter_binario()` | Cria os problemas one-vs-rest |
| `Perceptron` | Implementa o modelo manual |
| `treinar_perceptrons()` | Treina um modelo por classe |
| `prever_classe()` | Combina as respostas dos modelos |
| `calcular_acuracia()` | Avalia o conjunto de teste |
| `plot_erros()` | Exibe o erro por época |
| `plot_scatter_iris()` | Exibe relação entre pétalas |
| `plot_pairplot_iris()` | Exibe todas as relações do Iris |

## Resultados esperados

O resultado varia porque o embaralhamento usa `random.shuffle()` sem uma semente fixa. Em execuções comuns, a acurácia costuma ser alta, mas o valor exato pode mudar. O projeto deve ser interpretado principalmente como uma demonstração dos fundamentos do Perceptron.

Os gráficos permitem observar:

* a redução do erro médio ao longo das épocas;
* a separação das espécies por atributos;
* a dificuldade de separar versicolor e virginica;
* o comportamento de cada classificador binário.

## Observações

* A implementação usa apenas listas, `random` e `math` para o modelo.
* O scikit-learn aparece apenas para carregar o dataset.
* Os pesos são inicializados aleatoriamente.
* Para obter resultados reproduzíveis, pode-se definir uma semente antes do embaralhamento.