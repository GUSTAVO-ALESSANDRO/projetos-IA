import random
import math
import time
import tracemalloc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, accuracy_score, 
    ConfusionMatrixDisplay, classification_report
)

# Carrega o dataset Iris usando scikit-learn e retorna como DataFrame e listas
def ler_dados_sklearn():
    print("Carregando dados com scikit-learn...")

    # Carrega o dataset Iris
    iris = load_iris()

    # Cria um DataFrame com os dados e nomes das colunas
    df = pd.DataFrame(data=iris.data, columns=[
        'sepal_length', 'sepal_width', 'petal_length', 'petal_width'
    ])
    # Cria uma lista vazia para armazenar os nomes das classes
    nomes_classes = []

    # Para cada valor da lista de classes (iris.target)
    for i in iris.target:
        # Verifica qual é o nome da classe correspondente ao número
        nome = iris.target_names[i]  # Ex: 'setosa', 'versicolor', 'virginica'

        # Adiciona o prefixo 'Iris-' ao nome da classe
        nome_completo = 'Iris-' + nome

        # Adiciona o nome completo à lista
        nomes_classes.append(nome_completo)

    # Cria a nova coluna 'class' no DataFrame com os nomes formatados
    df['class'] = nomes_classes
    
    # Exibe estatísticas descritivas
    print("\nEstatísticas descritivas dos dados:")
    print(df.describe())

    # Exibe as primeiras 5 linhas
    print("\nPrimeiras 5 linhas do dataset:")
    print(df.head())

    
    # Dicionários para guardar os valores de média e desvio de cada coluna
    medias = {}
    desvios = {}

    # Normaliza os dados para que todos os atributos fiquem na mesma escala
    for coluna in ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']:
        media = df[coluna].mean()
        desvio = df[coluna].std()
        df[coluna] = (df[coluna] - media) / desvio  # Aplica a normalização: (valor - média) / desvio

        medias[coluna] = media
        desvios[coluna] = desvio

    # Retorna os dados como listas separadas por coluna
    return [
        df['sepal_length'].tolist(),
        df['sepal_width'].tolist(),
        df['petal_length'].tolist(),
        df['petal_width'].tolist(),
        df['class'].tolist()
    ], medias, desvios

# Divide os dados em treino e teste com base na porcentagem fornecida
def separar_dados_treino_e_teste(matriz_dados, porcentagem_teste):
    print("\nSeparando dados em treino e teste...")
    total = len(matriz_dados[0])
    qtd_teste = int(total * porcentagem_teste)

    indices = list(range(total))
    random.shuffle(indices)  # Embaralha os índices para aleatoriedade

    # separa os indices de testes e de treino
    indices_teste = indices[:qtd_teste]
    indices_treino = indices[qtd_teste:]

    matriz_treino = []
    matriz_teste = []

    # Para cada linha da matriz de dados
    for linha in matriz_dados:
        linha_treino = []  # Lista para armazenar os dados de treino
        linha_teste = []   # Lista para armazenar os dados de teste

        # Para cada índice embaralhado de treino
        for i in indices_treino:
            linha_treino.append(linha[i])  # Adiciona o valor correspondente à linha de treino

        # Para cada índice embaralhado de teste
        for i in indices_teste:
            linha_teste.append(linha[i])  # Adiciona o valor correspondente à linha de teste

        # Adiciona as linhas completas às matrizes finais
        matriz_treino.append(linha_treino)
        matriz_teste.append(linha_teste)

    print(f"Dados de treino: {len(indices_treino)} exemplos")
    print(f"Dados de teste: {len(indices_teste)} exemplos")
    return matriz_treino, matriz_teste

# Classe Multilayer Perceptron para classificação binária
class MLP:
    # Inicialização dos pesos e biases para uma arquitetura multicamadas (ex: [4, 5, 3])
    def __init__(self, arquitetura, taxa_aprendizado=0.01):
        print("\nInicializando MLP Multicamadas...")
        random.seed(42)  # Define semente fixa para reprodutibilidade
        self.arquitetura = arquitetura  # Ex: [4, 5, 3] -> 4 entradas, 5 ocultos, 3 saídas
        self.taxa_aprendizado = taxa_aprendizado
        
        self.pesos = []
        self.biases = []
        self.erros_por_epoca = []

        # Inicializa pesos e biases entre as camadas
        for i in range(len(arquitetura) - 1):
            entradas = arquitetura[i]
            saidas = arquitetura[i + 1]

            # Matriz de pesos (linhas = saídas da camada atual, colunas = entradas)
            matriz_w = []
            for _ in range(saidas):
                linha = []
                for _ in range(entradas):
                    linha.append(random.uniform(-1, 1))
                matriz_w.append(linha)

            vector_b = []
            for _ in range(saidas):
                vector_b.append(random.uniform(-1, 1))
            
            
            self.pesos.append(matriz_w)
            self.biases.append(vector_b)


    # Aplica a função sigmoide à entrada z, convertendo o valor bruto em uma saída entre 0 e 1
    # Fórmula: sigmoid(z) = 1 / (1 + e^(-z)), usada para suavizar a decisão binária
    def sigmoid(self, z):
        if z < -500:
            return 0.0
        if z > 500:
            return 1.0
        return 1 / (1 + math.exp(-z))

    # Calcula a derivada da sigmoide a partir da saída já ativada (a)
    def sigmoid_derivada(self, a):
        return a * (1.0 - a)

    # Propaga os dados da entrada até a saída, guardando as ativações de cada camada
    def forward(self, entrada):
        ativacoes = [entrada]
        sinal_atual = entrada

        for camada_idx in range(len(self.pesos)):
            W = self.pesos[camada_idx]
            b = self.biases[camada_idx]
            proxima_ativacao = []

            for neuronio_idx in range(len(W)):
                # Soma ponderada: z = somatorio de (w_i * x_i) + b

                # Inicializa a soma dos produtos
                soma_produtos = 0
                # Laço tradicional para calcular o produto escalar (dot product)
                for j in range(len(sinal_atual)):
                    soma_produtos += W[neuronio_idx][j] * sinal_atual[j]

                # Adiciona o bias ao resultado final
                z = soma_produtos + b[neuronio_idx]
                a = self.sigmoid(z)
                proxima_ativacao.append(a)

            sinal_atual = proxima_ativacao
            ativacoes.append(sinal_atual)

        return ativacoes

    # Prevê a classe final retornando o índice com maior ativação
    def prever(self, entrada):
        ativacoes = self.forward(entrada)
        saida_final = ativacoes[-1]
        # Retorna o índice do maior valor de saída
        return saida_final.index(max(saida_final))


    # Treina o MLP utilizando o algoritmo Backpropagation
    def treinar(self, X, Y_onehot, epocas=1000):
        print("Treinando MLP com Backpropagation...")

        for epoca in range(epocas):
            erro_total = 0

            for entrada, esperado in zip(X, Y_onehot):
                # Passo Forward
                ativacoes = self.forward(entrada)
                saida_final = ativacoes[-1]

                # Cálculo do Erro na Saída
                deltas_saida = []
                for j in range(len(esperado)):
                    erro = esperado[j] - saida_final[j]
                    erro_total += abs(erro)
                    delta = erro * self.sigmoid_derivada(saida_final[j])
                    deltas_saida.append(delta)

                # Propagação do Erro para as Camadas Ocultas (da última para a primeira)
                deltas = [None] * len(self.pesos)
                deltas[-1] = deltas_saida
                for camada_idx in range(len(self.pesos) - 2, -1, -1):
                    camada_oculta = ativacoes[camada_idx + 1]
                    W_seguinte = self.pesos[camada_idx + 1]
                    deltas_oculta = []
                    for k in range(len(camada_oculta)):
                        erro_oculto = sum(deltas[camada_idx + 1][j] * W_seguinte[j][k] for j in range(len(W_seguinte)))
                        delta_h = erro_oculto * self.sigmoid_derivada(camada_oculta[k])
                        deltas_oculta.append(delta_h)
                    deltas[camada_idx] = deltas_oculta

                # Atualização dos Pesos e Biases de todas as camadas (saída e ocultas)
                for camada_idx in range(len(self.pesos)):
                    entrada_camada = ativacoes[camada_idx]
                    for j in range(len(self.pesos[camada_idx])):
                        for k in range(len(entrada_camada)):
                            self.pesos[camada_idx][j][k] += self.taxa_aprendizado * deltas[camada_idx][j] * entrada_camada[k]
                        self.biases[camada_idx][j] += self.taxa_aprendizado * deltas[camada_idx][j]

            erro_medio = erro_total / len(X)
            self.erros_por_epoca.append(erro_medio)


    # Retorna a saída binária prevista para uma entrada e o erro médio do treinamento
    def resultado(self, entrada):
        previsao = self.prever(entrada)  # Aplica o modelo à entrada e obtém 0 ou 1
        erro_medio = sum(self.erros_por_epoca) / len(self.erros_por_epoca)  # Calcula o erro médio final
        return previsao, erro_medio  # Retorna a classe prevista e o desempenho médio


# Função que converte rótulos numéricos (0, 1, 2) para formato vetorial
def one_hot_encode(y, num_classes):
    vetores = []
    for rotulo in y:
        vetor = [0] * num_classes
        vetor[rotulo] = 1
        vetores.append(vetor)
    return vetores

# Função que normaliza um exemplo usando as médias e desvios calculados no treino
def normalizar_exemplo(exemplo, medias, desvios):
    # Lista com os nomes dos atributos na mesma ordem do exemplo
    atributos = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']

    exemplo_normalizado = []  # Lista para armazenar os valores normalizados

    # Para cada valor do exemplo (ex: 5.1, 3.5, 1.4, 0.2)
    for i in range(len(exemplo)):
        # Aplica a fórmula da normalização: (valor - média) / desvio
        valor = (exemplo[i] - medias[atributos[i]]) / desvios[atributos[i]]
        exemplo_normalizado.append(valor)  # Adiciona o valor normalizado à lista

    return exemplo_normalizado  # Retorna o exemplo já transformado

def calcular_metricas(y_real, y_pred):
    acc = accuracy_score(y_real, y_pred)
    prec = precision_score(y_real, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_real, y_pred, average='macro', zero_division=0)
    return {'Acurácia': acc, 'Precisão': prec, 'Revocação': rec}

def executar_experimento_hard(arquitetura, X_tr, X_te, y_tr, y_te):
    tracemalloc.start()
    inicio = time.perf_counter()

    # Converte rótulos numéricos em vetores One-Hot
    y_tr_encoded = one_hot_encode(y_tr, num_classes=len(set(y_tr)))

    # Instancia o MLP manual: [entradas] + camadas ocultas (igual ao hidden_layer_sizes) + [saídas]
    modelo = MLP(
        arquitetura=[len(X_tr[0])] + list(arquitetura) + [len(set(y_tr))],
        taxa_aprendizado=0.01
    )
    modelo.treinar(X_tr, y_tr_encoded, epocas=1500)
    y_pred = [modelo.prever(x) for x in X_te]

    tempo = time.perf_counter() - inicio
    _, mem_pico = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    metricas = calcular_metricas(y_te, y_pred)

    return {
        'Arquitetura': arquitetura,
        'Algoritmo': 'MLP Manual',
        'Tempo_s': tempo,
        'Memoria_KB': mem_pico / 1024,
        'Acuracia_perc': metricas['Acurácia'] * 100,
        'Precisao_perc': metricas['Precisão'] * 100,
        'Recall_perc': metricas['Revocação'] * 100,
        'Matriz': confusion_matrix(y_te, y_pred),
        'y_pred': y_pred,
        'loss_curve': modelo.erros_por_epoca  # Histórico de erro médio por época
    }

def plot_curva_aprendizado(erros_bruto, erros_norm):
    plt.figure(figsize=(10, 5))
    plt.plot(erros_bruto, label='Dados Brutos', color='red', alpha=0.8)
    plt.plot(erros_norm, label='Dados Normalizados', color='blue', alpha=0.8)
    plt.title('Taxa de Aprendizado / Erro Médio por Época')
    plt.xlabel('Épocas')
    plt.ylabel('Erro Médio')
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_matrizes_confusao(y_real, y_pred_bruto, y_pred_norm, classes):
    cm_bruto = confusion_matrix(y_real, y_pred_bruto)
    cm_norm = confusion_matrix(y_real, y_pred_norm)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Matriz de Confusão - Dados Brutos
    disp_bruto = ConfusionMatrixDisplay(confusion_matrix=cm_bruto, display_labels=classes)
    disp_bruto.plot(ax=axes[0], cmap='Reds', colorbar=False)
    axes[0].set_title('Matriz de Confusão - Dados Brutos')
    axes[0].set_xlabel('Classe Prevista')
    axes[0].set_ylabel('Classe Real')

    # Matriz de Confusão - Dados Normalizados
    disp_norm = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=classes)
    disp_norm.plot(ax=axes[1], cmap='Blues', colorbar=False)
    axes[1].set_title('Matriz de Confusão - Dados Normalizados')
    axes[1].set_xlabel('Classe Prevista')
    axes[1].set_ylabel('Classe Real')

    plt.tight_layout()
    plt.show()

    
def plot_comparativo_metricas(m_bruto, m_norm):
    metricas = ['Acurácia', 'Precisão', 'Revocação']
    valores_bruto = [m_bruto['Acurácia'], m_bruto['Precisão'], m_bruto['Revocação']]
    valores_norm = [m_norm['Acurácia'], m_norm['Precisão'], m_norm['Revocação']]

    x = np.arange(len(metricas))
    largura = 0.35

    plt.figure(figsize=(9, 6))
    plt.bar(x - largura/2, valores_bruto, largura, label='Dados Brutos', color='salmon')
    plt.bar(x + largura/2, valores_norm, largura, label='Dados Normalizados', color='skyblue')

    plt.ylabel('Pontuação (0.0 a 1.0)')
    plt.title('Comparativo de Desempenho: Dados Brutos vs. Normalizados')
    plt.xticks(x, metricas)
    plt.ylim(0, 1.1)
    
    for i in range(len(metricas)):
        plt.text(x[i] - largura/2, valores_bruto[i] + 0.02, f"{valores_bruto[i]:.2f}", ha='center')
        plt.text(x[i] + largura/2, valores_norm[i] + 0.02, f"{valores_norm[i]:.2f}", ha='center')

    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()

def main():
    # Carrega o dataset Iris
    iris = load_iris()
    X = iris.data.tolist()
    y = iris.target.tolist()

    # Mapeamento dos nomes reais das espécies de flores
    nomes_classes = list(iris.target_names)

    # Estrutura em DataFrame do Pandas
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    # Subtitui o numero do target pelo nome real da flor na visualização
    df['target'] = [nomes_classes[i] for i in iris.target]

    # Divisão Treino/Teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    # Normalização dos dados com MinMaxScaler
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train).tolist()
    X_test_scaled = scaler.transform(X_test).tolist()

    print("=" * 80)
    print("--- Primeiras 5 linhas do Dataset ---")
    print(df.head())
    print("=" * 80)

    print("\n" + "=" * 80)
    print("--- Divisão dos Dados ---")
    print(f"Total de amostras no Treino: {len(X_train)}")
    print(f"Total de amostras no Teste: {len(X_test)}")
    print(f"Dimensão de cada amostra: {len(X_train[0])} atributos (cm)")
    print("=" * 80)

    print("\nAvaliação de estatísticas de cada atributo:")
    print(df.describe())

    # Exibe as 5 primeiras linhas do treino SEM e COM normalização
    print("\n" + "=" * 80)
    print("--- Primeiras 5 linhas do Treino (Dados Brutos em cm) ---")
    for i in range(5):
        atributos_formatados = [round(v, 2) for v in X_train[i]]
        nome_flor = nomes_classes[y_train[i]]
        print(f"  Atributos: {atributos_formatados} | Classe: {nome_flor}")

    print("-" * 80)
    print("--- Primeiras 5 linhas do Treino (Normalizado Min-Max [0 a 1]) ---")
    for i in range(5):
        atributos_formatados = [round(v, 4) for v in X_train_scaled[i]]
        nome_flor = nomes_classes[y_train[i]]
        print(f"  Atributos: {atributos_formatados} | Classe: {nome_flor}")
    print("=" * 80)

    # Executa o experimento para a arquitetura (4, 3)
    arq = (4, 3)
    print("\n" + "=" * 80)
    print(f"                    AVALIAÇÃO MLP MANUAL PARA ARQUITETURA = {arq}")
    print("=" * 80)

    print("\n" + "=" * 80)
    print("[1/2] Treinando MLP (Manual) com DADOS BRUTOS...")
    print("=" * 80)

    # AVALIAÇÃO DADOS BRUTOS
    res_b = executar_experimento_hard(arq, X_train, X_test, y_train, y_test)
    print(f"\n[MLP MANUAL - DADOS BRUTOS]")
    print(f"Acurácia: {res_b['Acuracia_perc']:.2f}% | Precisão: {res_b['Precisao_perc']:.2f}% | Recall: {res_b['Recall_perc']:.2f}% | Tempo: {res_b['Tempo_s']:.5f}s | Memória: {res_b['Memoria_KB']:.2f} KB")
    print("\nDesempenho Detalhado por Flor:")
    print(classification_report(y_test, res_b['y_pred'], target_names=nomes_classes, zero_division=0))

    print("-" * 80)
    print("[2/2] Treinando MLP (Manual) com DADOS NORMALIZADOS...")
    print("-" * 80)

    # AVALIAÇÃO DADOS NORMALIZADOS
    res_n = executar_experimento_hard(arq, X_train_scaled, X_test_scaled, y_train, y_test)
    print(f"\n[MLP MANUAL - NORMALIZADO MIN-MAX]")
    print(f"Acurácia: {res_n['Acuracia_perc']:.2f}% | Precisão: {res_n['Precisao_perc']:.2f}% | Recall: {res_n['Recall_perc']:.2f}% | Tempo: {res_n['Tempo_s']:.5f}s | Memória: {res_n['Memoria_KB']:.2f} KB")
    print("\nDesempenho Detalhado por Flor:")
    print(classification_report(y_test, res_n['y_pred'], target_names=nomes_classes, zero_division=0))
    print("=" * 80)

    # Dicionários de métricas (escala 0.0 a 1.0 para o gráfico de barras)
    m_bruto = {
        'Acurácia': res_b['Acuracia_perc'] / 100,
        'Precisão': res_b['Precisao_perc'] / 100,
        'Revocação': res_b['Recall_perc'] / 100
    }
    m_norm = {
        'Acurácia': res_n['Acuracia_perc'] / 100,
        'Precisão': res_n['Precisao_perc'] / 100,
        'Revocação': res_n['Recall_perc'] / 100
    }

    # Exibição dos 3 Gráficos Padronizados
    plot_curva_aprendizado(res_b['loss_curve'], res_n['loss_curve'])
    plot_matrizes_confusao(y_test, res_b['y_pred'], res_n['y_pred'], nomes_classes)
    plot_comparativo_metricas(m_bruto, m_norm)

if __name__ == '__main__':
    main()