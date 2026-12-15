# projetos-IA

Repositório central de estudos práticos em Inteligência Artificial, Machine Learning, otimização e agentes inteligentes. Os projetos foram desenvolvidos em Python e reúne implementações feitas do zero, comparações com bibliotecas consolidadas, experimentos e análises gráficas.

Este repositório tem como objetivo demonstrar tanto o funcionamento teórico dos algoritmos quanto sua aplicação prática. Cada projeto possui uma pasta própria, um README detalhado e instruções para preparar o ambiente, executar os scripts e interpretar os resultados.

## Projetos

| Pasta | Projeto | Conteúdo principal |
| --- | --- | --- |
| [01-perceptron](https://www.google.com/search?q=./01-perceptron/) | Perceptron para Iris | Classificador binário feito do zero, one-vs-rest, normalização, acurácia e gráficos |
| [02-knn](https://www.google.com/search?q=./02-knn/) | KNN para Iris | Implementação manual e scikit-learn, comparação de K, normalização, tempo e memória |
| [03-kmeans](https://www.google.com/search?q=./03-kmeans/) | K-Means para Iris | Agrupamento manual e scikit-learn, cotovelo, silhouette, ARI, NMI e PCA |
| [04-mlpclassifier](https://www.google.com/search?q=./04-mlpclassifier/) | MLP para Iris e Wine | Redes neurais manuais e MLPClassifier, backpropagation, comparação e gráficos |
| [05-sistema-multiagentes](https://www.google.com/search?q=./05-sistema-multiagentes/) | Sistema Multiagentes | Supervisor, cotação, Wikipédia, alertas por CSV e envio de e-mail |
| [06-agentes-othello](https://www.google.com/search?q=./06-agentes-othello/) | Agentes para Othello | Interface Pygame, agente LLM com LangGraph, Minimax com poda Alpha-Beta e análise de partidas |
| [07-algoritmo-genetico](https://www.google.com/search?q=./07-algoritmo-genetico/) | Algoritmo Genético | Otimização de f(x) = x² - 3x + 4, roleta, cruzamento, mutação, elitismo e experimentos |

## README de cada projeto

* [Perceptron](https://www.google.com/search?q=./01-perceptron/README.md)
* [KNN](https://www.google.com/search?q=./02-knn/README.md)
* [K-Means](https://www.google.com/search?q=./03-kmeans/README.md)
* [MLPClassifier](https://www.google.com/search?q=./04-mlpclassifier/README.md)
* [Sistema Multiagentes](https://www.google.com/search?q=./05-sistema-multiagentes/README.md)
* [Agentes Othello](https://www.google.com/search?q=./06-agentes-othello/README.md)
* [Algoritmo Genético](https://www.google.com/search?q=./07-algoritmo-genetico/README.md)

## Visão geral dos algoritmos

### Perceptron

O Perceptron usa uma soma ponderada, bias e função sigmoide para resolver classificação binária. Como o Iris possui três classes, o projeto treina três perceptrons no formato one-vs-rest e combina suas saídas para determinar a classe final.

### KNN

O K-Nearest Neighbors classifica uma amostra pela classe mais frequente entre os K vizinhos mais próximos. O projeto compara uma implementação escrita em Python puro com `KNeighborsClassifier`, usando dados brutos e normalizados.

### K-Means

O K-Means encontra grupos sem rótulos por meio da atribuição de pontos ao centróide mais próximo e do recálculo iterativo dos centróides. Os experimentos comparam uma implementação própria com `KMeans` do scikit-learn.

### MLPClassifier

O MLP é uma rede neural multicamadas. Os scripts manuais implementam forward propagation e backpropagation, enquanto os scripts com scikit-learn usam `MLPClassifier`. Os dados utilizados são Iris e Wine.

### Sistema Multiagentes

O sistema usa LangGraph para orquestrar um supervisor e agentes especialistas. Ele consulta cotações, pesquisa na Wikipédia, cria alertas, monitora condições periodicamente e envia e-mails pelo Gmail.

### Agentes Othello

O projeto combina uma interface gráfica de Othello, um agente baseado em LLM e um agente determinístico com Minimax e poda Alpha-Beta. As partidas são registradas em CSV para comparação de resultados.

### Algoritmo Genético

O Algoritmo Genético representa valores de x como cromossomos binários e evolui uma população por seleção por roleta, cruzamento multiponto, mutação bit-flip e elitismo. O objetivo é aproximar o mínimo de f(x) = x² - 3x + 4.

## Estrutura do repositório

```text
projetos-IA/
|-- README.md
|-- 01-perceptron/
|-- 02-knn/
|-- 03-kmeans/
|-- 04-mlpclassifier/
|-- 05-sistema-multiagentes/
|-- 06-agentes-othello/
`-- 07-algoritmo-genetico/

```

## Preparação geral do ambiente

Recomenda-se criar um ambiente virtual separado para cada projeto.

### Windows - PowerShell

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

```

### Windows - Prompt de Comando

```bat
python -m venv venv
venv\Scripts\activate.bat
python -m pip install --upgrade pip

```

### Linux ou macOS

```bash
python3 -m venv venv
source venv/bin/activate
python3 -m pip install --upgrade pip

```

Cada README filho informa o comando de instalação próprio. Para desativar o ambiente virtual, use:

```bash
deactivate

```

## Ordem sugerida de estudo

1. **Perceptron:** fundamentos de neurônio, soma ponderada, ativação e treinamento.
2. **KNN:** classificação por proximidade e efeito da normalização.
3. **K-Means:** agrupamento sem rótulos e avaliação de clusters.
4. **MLP:** redes multicamadas, forward propagation e backpropagation.
5. **Sistema Multiagentes:** orquestração de agentes, ferramentas e tarefas externas.
6. **Agentes Othello:** integração de regras, interface, LLM e busca adversarial.
7. **Algoritmo Genético:** busca populacional e otimização.

## Observações

* Os datasets Iris e Wine são carregados pelas funções do scikit-learn e não exigem download manual.
* Os resultados dependem da versão das bibliotecas, da máquina e, em alguns scripts, da aleatoriedade.
* Os experimentos com tempo e memória são indicativos. Para comparações mais confiáveis, execute várias vezes e use uma máquina com carga semelhante.