import random
import math
import pandas as pd
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import seaborn as sns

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
    # Isso ajuda o Perceptron a aprender melhor, sem ser influenciado por atributos com valores maiores
    for coluna in ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']:
        media = df[coluna].mean()  # Calcula a média da coluna
        desvio = df[coluna].std()  # Calcula o desvio padrão da coluna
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

    # Para cada linha (coluna original) da matriz de dados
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

# converte a ultima coluna em binario, ou seja, converte o nome da class da iris para 0 ou 1
def converter_binario(matriz_treino, matriz_teste, classe_alvo):
    # Cria novas matrizes para armazenar os dados convertidos
    nova_matriz_treino = []
    nova_matriz_teste = []

    # Copia todas as linhas de atributos (exceto a última linha de classe) para as novas matrizes
    for i in range(len(matriz_treino) - 1):
        nova_matriz_treino.append(matriz_treino[i])
        nova_matriz_teste.append(matriz_teste[i])

    # Converte a linha de classe da matriz de treino para binária (1 se for a classe alvo, se não 0)
    linha_binaria_treino = []  # Nova linha de classe binária para treino
    for classe in matriz_treino[-1]:  # Percorre a última linha da matriz de treino (classes originais)
        if classe == classe_alvo:
            linha_binaria_treino.append(1)  # Marca como 1 se for a classe alvo
        else:
            linha_binaria_treino.append(0)  # Marca como 0 caso contrário

    # Converte a linha de classe da matriz de teste para binária
    linha_binaria_teste = []  # Nova linha de classe binária para teste
    for classe in matriz_teste[-1]:  # Percorre a última linha da matriz de teste (classes originais)
        if classe == classe_alvo:
            linha_binaria_teste.append(1)  # Marca como 1 se for a classe alvo
        else:
            linha_binaria_teste.append(0)  # Marca como 0 caso contrário

    # Adiciona as linhas binárias como última linha das novas matrizes
    nova_matriz_treino.append(linha_binaria_treino)
    nova_matriz_teste.append(linha_binaria_teste)

    # Retorna as matrizes atualizadas com classes binárias
    return nova_matriz_treino, nova_matriz_teste

# Classe Perceptron para classificação binária
class Perceptron:
    def __init__(self, matriz_treino, taxa_aprendizado=0.1):
        print("\nInicializando Perceptron...")  # Mensagem de início da configuração do modelo

        # Transforma as linhas de atributos em exemplos (transposição da matriz), menos a ultima linha
        self.X = list(zip(*matriz_treino[:-1]))  # Cada item de self.X é um exemplo com seus atributos

        # Armazena os rótulos esperados (última linha da matriz)
        self.y = matriz_treino[-1]  # Lista com os valores binários esperados (0 ou 1)

        # Inicializa os pesos com valores aleatórios entre -1 e 1, um para cada atributo
        self.pesos = []  # Lista de pesos sinápticos
        for i in range(len(self.X[0])):  # Para cada atributo do exemplo
            peso_aleatorio = random.uniform(-1, 1)  # Gera um peso aleatório
            self.pesos.append(peso_aleatorio)  # Adiciona à lista de pesos

        # Inicializa o bias com valor aleatório entre -1 e 1
        self.bias = random.uniform(-1, 1)  # Termo de ajuste adicional na ativação

        # Define a taxa de aprendizado (quanto os pesos mudam a cada correção)
        self.taxa_aprendizado = taxa_aprendizado

        # Cria uma lista para armazenar o erro médio de cada época durante o treinamento
        self.erros_por_epoca = []
        
        # Lista para armazenar os pesos finais e bias após o treinamento
        self.pesos_final = []


    # Aplica a função sigmoide à entrada z, convertendo o valor bruto em uma saída entre 0 e 1
    # Fórmula: sigmoid(z) = 1 / (1 + e^(-z)), usada para suavizar a decisão binária
    def sigmoid(self, z):
        return 1 / (1 + math.exp(-z))

    # Soma ponderada das entradas + bias: z = Σ(w_i * x_i) + b
    # Calcula a soma ponderada das entradas com os pesos e adiciona o bias
    def ativacao_bruta(self, entrada):
        soma = 0  # Acumulador da soma ponderada
        for i in range(len(entrada)):
            # Multiplica peso pelo valor da entrada
            produto = self.pesos[i] * entrada[i]  # w_i(peso) * x_i(elemento)
            soma += produto  # Soma ao acumulador Σ(w_i * x_i)
        soma += self.bias  # Adiciona o bias ao final, z = Σ(w_i * x_i) + b
        return soma  # Retorna o valor da ativação bruta

    # Calcula a saída do modelo para uma entrada e retorna 0 ou 1
    def prever(self, entrada):
        z = self.ativacao_bruta(entrada)  # Calcula a soma ponderada das entradas + bias
        saida = self.sigmoid(z)           # Aplica a função sigmoide para obter um valor entre 0 e 1

        # Se a saída for maior ou igual a 0.5, considera classe 1 (positiva)
        if saida >= 0.5:
            return 1
        else:
            return 0  # Caso contrário, considera classe 0 (negativa)


    # Treina o Perceptron ajustando os pesos e o bias com base nos erros de previsão
    def treinar(self, epocas=100, pesos=None):
        print("Treinando modelo...")  # Mensagem de início do treinamento
        
        
        # Verifica se os pesos foram passados
        if pesos:
            print("Pesos recebidos, continuando o treinamento...")
            
            # Copia os pesos recebidos para os pesos atuais
            for i in range(len(self.pesos)):
                self.pesos[i] = pesos[i]
            
            # O último valor da lista é o bias
            self.bias = pesos[len(pesos) - 1]
        else:
            print("Nenhum peso recebido, começando com valores aleatórios...")

        # Executa o treinamento por várias épocas (passadas completas pelos dados)
        for epoca in range(epocas):
            erro_total = 0  # Acumulador do erro da época

            # Para cada exemplo de entrada e seu valor esperado (rótulo)
            for entrada, esperado in zip(self.X, self.y):
                z = self.ativacao_bruta(entrada)  # Calcula a soma ponderada + bias
                saida = self.sigmoid(z)           # Aplica a função sigmoide para obter saída entre 0 e 1

                erro = esperado - saida           # Calcula o erro: diferença entre valor real e previsto
                erro_total += abs(erro)           # Soma o erro absoluto para medir desempenho da época

                # Atualiza cada peso com base no erro e na entrada correspondente
                for i in range(len(self.pesos)):
                    ajuste = self.taxa_aprendizado * erro * entrada[i]  # Fórmula: w_i = w_i + η * erro * x_i
                    self.pesos[i] += ajuste  # Aplica o ajuste ao peso

                # Atualiza o bias com base no erro
                self.bias += self.taxa_aprendizado * erro  # Fórmula: b = b + η * erro

            # Calcula e armazena o erro médio da época para análise posterior
            erro_medio = erro_total / len(self.X)
            self.erros_por_epoca.append(erro_medio)
            
        # Exibe os pesos finais e o bias após o treinamento
        print("\nPesos finais aprendidos:")
        for i, peso in enumerate(self.pesos):
            print(f"w{i+1}: {peso:.5f}")
        print(f"Bias final: {self.bias:.5f}")
        
        # Salva os pesos e bias finais em uma lista
        self.pesos_final = self.pesos.copy()
        self.pesos_final.append(self.bias)


    # Retorna a saída binária prevista para uma entrada e o erro médio do treinamento
    def resultado(self, entrada):
        previsao = self.prever(entrada)  # Aplica o modelo à entrada e obtém 0 ou 1
        erro_medio = sum(self.erros_por_epoca) / len(self.erros_por_epoca)  # Calcula o erro médio final
        return previsao, erro_medio  # Retorna a classe prevista e o desempenho médio


# Treina um Perceptron para cada classe (one-vs-rest)
# Função que treina um Perceptron para cada classe do conjunto Iris
def treinar_perceptrons(dados, porcentagem_teste, classes):
    print("\nTreinando Perceptrons para cada classe...")
    
    perceptrons = [] # Lista para armazenar os modelos treinados
    
    m_treino, m_teste = separar_dados_treino_e_teste(dados, porcentagem_teste)  # Divide os dados em treino e teste

    # Para cada classe, prepara os dados e treina um Perceptron
    for classe in classes:
        print(f"\nPreparando dados para classe: {classe}")  # Indica qual classe está sendo processada
        treino, teste = converter_binario(m_treino, m_teste, classe)
        p = Perceptron(treino, taxa_aprendizado=0.05)  # Cria um Perceptron com os dados de treino da classe atual
        p.treinar(epocas=200)             # Treina o modelo ajustando os pesos e bias
        perceptrons.append(p)   # Adiciona o modelo treinado à lista

    return perceptrons, m_teste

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

# Decide a classe da entrada com base nas respostas dos 3 Perceptrons
def prever_classe(entrada, perceptrons, classes):
    saidas = []  # Lista para guardar as saídas binárias (0 ou 1) de cada Perceptron
    erros = []   # Lista para guardar o erro médio de cada Perceptron

    # Para cada Perceptron, calcula a saída e o erro para a entrada
    for p in perceptrons:
        saida, erro = p.resultado(entrada)  # Aplica o modelo à entrada
        saidas.append(saida)                # Guarda a saída binária (0 ou 1)        
        erros.append(erro)                  # Guarda o erro médio do modelo

    ativados = saidas.count(1)  # Conta quantos Perceptrons ativaram (retornaram 1)

    # Caso apenas um Perceptron tenha ativado, essa é a classe prevista
    if ativados == 1:
        return classes[saidas.index(1)]

    # Caso nenhum tenha ativado, escolhe o que mais erra (provavelmente errou ao não ativar)
    elif ativados == 0:
        maior_erro = max(erros)
        return classes[erros.index(maior_erro)]

    # Caso dois ou mais tenham ativado, escolhe o que menos erra (mais confiável)
    else:
        menor_erro = min(erros)
        return classes[erros.index(menor_erro)]

# Avalia o desempenho do modelo calculando a acurácia sobre os dados de teste
def calcular_acuracia(matriz_teste, perceptrons, classes):
    print("\nCalculando acurácia do modelo...")  # Mensagem de início da avaliação

    acertos = 0  # Contador de previsões corretas
    total = len(matriz_teste[0])  # Número total de exemplos de teste

    # Para cada exemplo de teste
    for i in range(total):
        entrada = []  # Lista com os 4 atributos do exemplo
        for j in range(4):  # Os atributos estão nas 4 primeiras linhas da matriz
            entrada.append(matriz_teste[j][i])  # Coleta o valor do atributo j para o exemplo i

        # Corrige o nome da classe real para bater com os nomes usados nos perceptrons
        classe_real = matriz_teste[4][i]

        # Usa os Perceptrons para prever a classe
        classe_prevista = prever_classe(entrada, perceptrons, classes)

        # Compara se a previsão está correta
        if classe_prevista == classe_real:
            acertos += 1  # Incrementa se a previsão estiver correta

    # Calcula a acurácia como a proporção de acertos sobre o total de exemplos
    return acertos / total


# Plota o erro médio por época em gráficos separados para cada Perceptron
def plot_erros(perceptrons, classes):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))  # Cria 3 gráficos lado a lado

    for i, p in enumerate(perceptrons):
        axs[i].plot(p.erros_por_epoca, color='blue')
        axs[i].set_title(f"Erro - {classes[i]}")
        axs[i].set_xlabel("Épocas")
        axs[i].set_ylabel("Erro médio")
        axs[i].grid(True)

    plt.tight_layout()  # Ajusta o espaçamento entre os gráficos
    plt.show()

# Gráfico de dispersão mostrando relações entre medidas de pétalas e sépalas
def plot_scatter_iris():
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=[
        'sepal_length', 'sepal_width', 'petal_length', 'petal_width'
    ])
    df['class'] = [iris.target_names[i] for i in iris.target]

    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x='petal_length', y='petal_width', hue='class', palette='Set1')
    plt.title("Relação entre comprimento e largura das pétalas")
    plt.xlabel("Comprimento da pétala (cm)")
    plt.ylabel("Largura da pétala (cm)")
    plt.grid(True)
    plt.show()

    
# Gráfico pairplot mostrando todas as relações entre atributos
def plot_pairplot_iris():
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['class'] = [iris.target_names[i] for i in iris.target]

    sns.pairplot(df, hue='class', palette='Set1')
    plt.suptitle("Relações entre atributos do dataset Iris", y=1.02)
    plt.show()

def main():
    porcentagem_teste = 0.3  # porcentagem de teste = 30%
    classes = ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']

    print("\nIniciando execução principal...")

    # Carrega os dados normalizados e também retorna as médias e desvios usados
    dados, medias, desvios = ler_dados_sklearn()

    # Treina os Perceptrons com os dados normalizados
    perceptrons, matriz_teste = treinar_perceptrons(dados, porcentagem_teste, classes)

    # Calcula a acurácia do modelo com os dados de teste
    acuracia = calcular_acuracia(matriz_teste, perceptrons, classes)
    print(f"\nAcurácia final do modelo: {acuracia:.2f}")

    # Previsão com dados estáticos — exemplo 1
    exemplo = [4.5, 3.6, 1.3, 0.2]  # Dados originais (não normalizados)
    exemplo = normalizar_exemplo(exemplo, medias, desvios)  # Normaliza o exemplo
    classe_predita = prever_classe(exemplo, perceptrons, classes)
    print(f"\nPrevisão para entrada [5.1, 3.5, 1.4, 0.2]: {classe_predita}")

    # Previsão com dados estáticos — exemplo 2
    exemplo = [6.2, 2.9, 4.3, 1.3]
    exemplo = normalizar_exemplo(exemplo, medias, desvios)
    classe_predita = prever_classe(exemplo, perceptrons, classes)
    print(f"\nPrevisão para entrada [7.0, 3.2, 4.7, 1.4]: {classe_predita}")

    # Previsão com dados estáticos — exemplo 3
    exemplo = [6.7, 3.0, 5.8, 2.2]
    exemplo = normalizar_exemplo(exemplo, medias, desvios)
    classe_predita = prever_classe(exemplo, perceptrons, classes)
    print(f"\nPrevisão para entrada [6.3, 3.3, 6.0, 2.5]: {classe_predita}")

    # Gráficos de análise
    print("\nAnálise gráfica...")
    plot_erros(perceptrons, classes)
    plot_scatter_iris()
    plot_pairplot_iris()

# Executa o programa
if __name__ == '__main__':
    main()
