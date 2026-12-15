# MLP - Redes Neurais para Iris e Wine

## Sobre o projeto

Este projeto compara redes neurais MLP implementadas do zero com `MLPClassifier` do scikit-learn. Os experimentos usam os datasets Iris e Wine e comparam dados brutos com dados normalizados por Min-Max.

A versão manual implementa forward propagation, backpropagation, sigmoide, one-hot encoding, ajuste de pesos e biases. Os scripts com scikit-learn usam o otimizador Adam e a classe `MLPClassifier`.

## Arquivos esperados nesta pasta

| Arquivo | Função |
| --- | --- |
| `mlpC_iris_hard.py` | MLP manual para Iris |
| `mlpC_iris_sk.py` | MLPClassifier para Iris |
| `mlpC_wine_hard.py` | MLP manual para Wine |
| `mlpC_wine_sk.py` | MLPClassifier para Wine |
| `Relatorio_MLPClassifier_Diego_Gustavo.pdf` | Relatório de descrição e comparação entre as implementações |
| `SlideMLPC.pdf` | Slide para a apresentação da implementação e suas comparações |

## Estrutura dos experimentos

### Iris

* 4 entradas;
* 3 classes;
* arquitetura testada `(4, 3)` no script com scikit-learn;
* divisão 70% treino e 30% teste;
* comparação de dados brutos e normalizados.

### Wine

* 13 entradas;
* 3 classes;
* arquitetura testada `(13, 25, 7, 3)` no script com scikit-learn;
* divisão 70% treino e 30% teste;
* comparação de dados brutos e normalizados.

## Implementação manual

A classe `MLP` guarda pesos, biases e erro por época. O treinamento executa:

1. forward propagation;
2. cálculo do erro na saída;
3. cálculo dos deltas;
4. backpropagation para camadas anteriores;
5. atualização dos pesos e biases;
6. registro do erro médio da época.

Os scripts manuais usam `random`, `math`, listas e matrizes Python. A normalização é feita pela média e desvio padrão; a comparação com Min-Max também usa `MinMaxScaler`.

## Implementação com scikit-learn

Os scripts `_sk.py` instanciam `MLPClassifier` com:

* solver Adam;
* taxa de aprendizado inicial 0.01;
* até 2000 iterações;
* semente fixa 42.

Eles exibem acurácia, precisão, recall, matriz de confusão, curva de perda e comparação entre dados brutos e normalizados.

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

MLP manual para Iris:

```bash
python mlpC_iris_hard.py

```

MLPClassifier para Iris:

```bash
python mlpC_iris_sk.py

```

MLP manual para Wine:

```bash
python mlpC_wine_hard.py

```

MLPClassifier para Wine:

```bash
python mlpC_wine_sk.py

```

## O que os scripts mostram

Os scripts apresentam:

* estatísticas descritivas;
* primeiras amostras;
* divisão treino/teste;
* dados brutos e normalizados;
* acurácia, precisão e recall;
* relatório por classe;
* matriz de confusão;
* curva de erro ou perda;
* comparação gráfica entre dados brutos e normalizados;
* tempo e pico de memória.

Os gráficos são exibidos em janelas interativas. Feche cada janela para prosseguir.

## Resultados esperados

* A normalização costuma melhorar a estabilidade do treinamento.
* O Wine possui maior dimensionalidade e exige uma arquitetura maior.
* O MLP manual torna visíveis os passos matemáticos do backpropagation.
* O MLPClassifier tende a convergir mais rapidamente e com menos código.
* Os resultados podem variar com a semente e a versão do scikit-learn.

Os scripts usam semente fixa em vários pontos, mas o treinamento manual pode depender da ordem de embaralhamento. Para resultados reproduzíveis, fixe a semente do `random` e da divisão dos dados.

## Principais funções

| Função | Papel |
| --- | --- |
| `ler_dados_sklearn()` | Carrega o dataset e normaliza atributos |
| `separar_dados_treino_e_teste()` | Divide os dados |
| `MLP` | Implementa a rede manual |
| `forward()` | Calcula ativações das camadas |
| `treinar()` | Executa backpropagation |
| `prever()` | Retorna a classe com maior saída |
| `executar_experimento_hard()` | Mede recursos e métricas |
| `executar_experimento_sk()` | Treina o MLPClassifier |
| `plot_*` | Gera curvas, matrizes e comparativos |

## Observações

* Os datasets Iris e Wine são fornecidos pelo scikit-learn.
* Os scripts manuais não usam uma biblioteca de deep learning.
* Os scripts com scikit-learn usam a implementação otimizada da biblioteca.
* Os arquivos podem ser usados para comparar teoria e praticidade.