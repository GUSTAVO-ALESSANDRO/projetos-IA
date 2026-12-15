import pandas as pd
import matplotlib.pyplot as plt
import time
import tracemalloc
import numpy as np
import random

from sklearn.datasets import load_iris
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from sklearn.decomposition import PCA

# Carrega a base de dados Iris
iris = load_iris()

# Mapeamento dos nomes reais das espécies de flores
nomes_classes = list(iris.target_names)

# Estrutura em DataFrame do Pandas
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)

# Subtitui o numero do target pelo nome real da flor na visualização
df['target'] = iris.target_names[iris.target]

# Converte direto os dados do iris em listas nativas do Python
dados_brutos = iris.data.tolist()

# Instancia o Min-Max Scaler
scaler = MinMaxScaler()

# normaliza os dados
dados_normalizados = scaler.fit_transform(dados_brutos)

class KMeans:
    def __init__(self, k=3, max_iter=300, random_state=42):
        self.k = k
        self.max_iter = max_iter
        self.random_state = random_state
        
        # Atributos preenchidos durante o treinamento
        self.centroides = []
        self.labels = []

    def fit(self, dados):        
        self.inicializa_centroides(dados)
        iteracao = 0
        convergiu = False

        while (iteracao < self.max_iter and not convergiu):
            iteracao += 1
            
            # guarda os centróides antigos para checar a convergência depois
            centroides_antigos = np.copy(self.centroides)

            # associa cada ponto ao centróide mais próximo
            self.define_grupos(dados)

            # Recalcula a posição dos centróides
            self.recalcula_centroides(dados)

            # Verifica se os centróides mudaram de posição
            convergiu = self.verifica_convergencia(centroides_antigos, self.centroides)

    def inicializa_centroides(self, dados):
        # Garante reprodutibilidade na inicialização aleatória
        random.seed(self.random_state)

        # Cria uma lista de índices [0, 1, 2, ..., len(dados)-1]
        indices_possiveis = list(range(len(dados)))
        
        # Sorteia K índices sem repetir
        indices_sorteados = random.sample(indices_possiveis, self.k)

        # armazena os centroides
        for idx in indices_sorteados:
            self.centroides.append(dados[idx])

    def define_grupos(self, dados):
        # Atualiza self.labels com o índice do centróide mais próximo para cada item

        # Reinicia a lista de labels
        self.labels = []

        # calcula para cada dado o centroide mais perto
        for item in dados:
            #lista temporaria que armazena as distancias dos centroides a um item
            dist = []

            # calcula a distancia de um item a todos os centroides
            for centr in self.centroides:
                dist.append(self.distancia_euclidiana(centr, item))
            
            # Encontra a menor distancia
            menor_distancia = min(dist)

            # Descobre o indice do centroide mais perto e armazena no labels
            self.labels.append(dist.index(menor_distancia))
        
        
    def recalcula_centroides(self, dados):
        # media das amostras associadas a cada clusters

        # para cada cluster
        for i in range(self.k):
            #lista temporaria que armazena todos os item de uma classe
            list_classe = []
            # para cada item
            for j in range(len(dados)):
                # Verifica se o rótulo do item j é igual ao cluster i
                if self.labels[j] == i:
                    list_classe.append(dados[j])

            # calcula nova posição do centroide
            if len(list_classe) > 0:
                self.centroides[i] = self.calcula_posicao_centroide(list_classe)

    def calcula_posicao_centroide(self, lista):
        #calcula a posição do centroide com base na media de todos os itens

        # Descobre a quantidade de atributos/dimensões dinamicamente
        qtd_atributos = len(lista[0])

        # Inicializa o vetor do novo centróide com zeros
        novo_centroide = [0] * qtd_atributos

        # calcula média de cada eixo(caracteristica) para a nova posição do eixo
        for i in range(qtd_atributos):
            soma = 0
            for item in lista:
                soma += item[i]
            novo_centroide[i] = soma / len(lista)

        return novo_centroide
            
    
    def verifica_convergencia(self, centroides_antigos, centroides_novos):
        # Percorre cada centroide
        for i in range(len(centroides_antigos)):
            # Percorre cada dimensão do centroide
            for j in range(len(centroides_antigos[i])):
                # Se houver qualquer diferença, os centroides ainda não convergiram
                if centroides_antigos[i][j] != centroides_novos[i][j]:
                    return False
        
        # Se passou por tudo e não achou nenhuma diferença, convergiu!
        return True

    def distancia_euclidiana(self, item1, item2):
        soma_quadrados = 0

        # Percorre os atributos correspondentes dos dois itens
        for a, b in zip(item1, item2):
            soma_quadrados += (a - b) ** 2

        # Retorna a raiz quadrada da soma dos quadrados
        return soma_quadrados ** 0.5


# Métricas

def calcular_wcss(modelo, X):
    # Acumulador para a soma dos quadrados das distâncias
    wcss_total = 0.0

    # Percorre cada ponto dos dados
    for i in range(len(X)):
        ponto = X[i]
        
        # Descobre qual é o centróide que o ponto pertence
        indice_cluster = modelo.labels[i]
        centroide_do_ponto = modelo.centroides[indice_cluster]

        # Calcula a distância do ponto até seu centróide
        dist = modelo.distancia_euclidiana(ponto, centroide_do_ponto)

        # Eleva a distância ao quadrado e acumula no total
        wcss_total += dist ** 2

    return wcss_total


def calcular_silhouette_score(X, labels):
    # Se o número de clusters únicos for menor que 2 (ex: k=1), o Silhouette Score não pode ser calculado.
    if len(set(labels)) < 2:
        return -1.0

    # Retorna o Silhouette Score médio do agrupamento
    return float(silhouette_score(X, labels))


def calcular_metrica_ari(target_real, labels_preditos):
    # Calcula o Adjusted Rand Index (ARI) para comparar o agrupamento com os rótulos reais
    return float(adjusted_rand_score(target_real, labels_preditos))


def calcular_metrica_nmi(target_real, labels_preditos):
    # Calcula a Normalized Mutual Information (NMI) entre os rótulos reais e os clusters
    return float(normalized_mutual_info_score(target_real, labels_preditos))


def calcular_metodos_avaliacao(modelo, X, target_real=None):
    # Agrupa e consolida o cálculo de todas as métricas (WCSS, Silhouette, ARI, NMI) em um dicionário
    wcss = calcular_wcss(modelo, X)
    silhouette = calcular_silhouette_score(X, modelo.labels)

    resultado = {"wcss": wcss, "silhouette": silhouette}

    # Se os rótulos reais forem fornecidos, calcula as métricas externas de validação
    if target_real is not None:
        resultado["ari"] = calcular_metrica_ari(target_real, modelo.labels)
        resultado["nmi"] = calcular_metrica_nmi(target_real, modelo.labels)

    return resultado


# Visualização


def plotar_metodo_cotovelo(valores_k, lista_wcss):
    # Gera o gráfico do Método do Cotovelo (K vs WCSS) para achar o K ideal.
    plt.figure(figsize=(8, 5))
    plt.plot(valores_k, lista_wcss, marker="o", linestyle="--", color="b")
    plt.title("Método do Cotovelo (Elbow Method)")
    plt.xlabel("Número de Clusters (K)")
    plt.ylabel("Inércia / WCSS")
    plt.xticks(valores_k)
    plt.grid(True)
    plt.show()


def plotar_silhouette_por_k(valores_k, lista_silhouette):
    #Gera o gráfico do Silhouette Score em função de K para avaliar a qualidade dos grupos.
    plt.figure(figsize=(8, 5))
    plt.plot(valores_k, lista_silhouette, marker="s", linestyle="-", color="g")
    plt.title("Silhouette Score por Número de Clusters (K)")
    plt.xlabel("Número de Clusters (K)")
    plt.ylabel("Silhouette Score Médio")
    plt.xticks(valores_k)
    plt.grid(True)
    plt.show()


def plotar_clusters_2d_pca(X, labels, centroides, k, titulo="Clusters K-Means em 2D (PCA)"):
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)
    centroides_pca = pca.transform(centroides)

    plt.figure(figsize=(10, 6))

    paleta_base = [
        "red",
        "lime",
        "blue",
        "yellow",
        "magenta",
        "purple",
        "orange",
        "cyan",
    ]

    # Preenche a lista de cores
    cores = []
    for i in range(k):
        # O operador % garante que, se k > 8, ele repete as cores sem dar erro
        cor_escolhida = paleta_base[i % len(paleta_base)]
        cores.append(cor_escolhida)

    # Plota os pontos de cada cluster
    for i in range(k):
        pontos_cluster = X_pca[np.array(labels) == i]
        plt.scatter(
            pontos_cluster[:, 0],
            pontos_cluster[:, 1],
            color=cores[i],
            alpha=0.6,
            edgecolors="black",
            linewidths=0.5,
            label=f"Cluster {i}",
        )

    # Plota os centróides separadamente
    for i in range(k):
        plt.scatter(
            centroides_pca[i, 0],
            centroides_pca[i, 1],
            s=280,
            color=cores[i],
            marker="X",
            edgecolors="black",
            linewidths=2,
            label=f"Centróide {i}",
        )

    plt.title(f"{titulo} (K = {k})")
    plt.xlabel("Componente Principal 1 (PC1)")
    plt.ylabel("Componente Principal 2 (PC2)")
    plt.grid(True, linestyle="--", alpha=0.5)

    # Separa as legendas de Clusters e Centróides
    handles, labels_legend = plt.gca().get_legend_handles_labels()

    handles_clusters = handles[:k]
    labels_clusters = labels_legend[:k]

    handles_centroides = handles[k:]
    labels_centroides = labels_legend[k:]

    # Legenda dos Clusters
    legenda_clusters = plt.legend(
        handles_clusters,
        labels_clusters,
        title="Clusters",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    # Mantém a primeira legenda na tela
    plt.gca().add_artist(legenda_clusters)

    # Legenda dos Centróides
    plt.legend(
        handles_centroides,
        labels_centroides,
        title="Centróides",
        bbox_to_anchor=(1.02, 0.45),
        loc="upper left",
    )

    plt.tight_layout()
    plt.show()


# Análises

def executar_experimento_hard(k, dados, target_real=None, max_iter=300, random_state=77):
    #Executa o KMeans, mede tempo e pico de memória com tracemalloc, e retorna o modelo e as métricas.

    # Inicia o rastreamento de alocação de memória e contagem de tempo
    tracemalloc.start()
    tempo_inicio = time.perf_counter()

    # Instancia e treina o modelo K-Means
    modelo = KMeans(k=k, max_iter=max_iter, random_state=random_state)
    modelo.fit(dados)

    # Finaliza a medição de tempo e memória
    tempo_fim = time.perf_counter()
    _, memoria_pico = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Calcula todas as métricas de avaliação
    metricas = calcular_metodos_avaliacao(modelo, dados, target_real)

    # Adiciona os recursos computacionais consumidos ao dicionário de métricas
    metricas["tempo_ms"] = (tempo_fim - tempo_inicio) * 1000
    metricas["memoria_pico_kb"] = memoria_pico / 1024

    return modelo, metricas


def analisar_distribuicao_classes_por_cluster(labels_preditos, target_real, nomes_classes):
    # Cruza os clusters formados com as classes reais do Iris para analisar a composição dos grupos.

    # Mapeia os índices numéricos para os nomes das espécies
    especies_reais = [nomes_classes[idx] for idx in target_real]

    # Cria um DataFrame para facilitar o agrupamento
    df_analise = pd.DataFrame({"Cluster_Predito": labels_preditos, "Especie_Real": especies_reais})

    # Gera a matriz de contingência (frequência cruzada)
    tabela_contingencia = pd.crosstab(
        df_analise["Cluster_Predito"],
        df_analise["Especie_Real"],
        margins=True,
        margins_name="Total",
    )

    return tabela_contingencia


# Execução isolada caso rode este arquivo sozinho
if __name__ == "__main__":
    valores_k = list(range(1, 7))

    # Listas para guardar as métricas ao longo de K para AMBOS os conjuntos
    wcss_brutos = []
    silhouette_brutos = []
    
    wcss_normalizados = []
    silhouette_normalizados = []

    # Dicionários para guardar os modelos treinados para plotar o PCA depois
    modelos_brutos = {}
    modelos_norm = {}

    target_real = iris.target

    print("=" * 80)
    print("--- Primeiras 5 linhas do Dataset ---")
    print(df.head())
    print("=" * 80)

    # Exibe as 5 primeiras linhas dos dados Brutos e Normalizados
    print("\n" + "=" * 80)
    print("--- Primeiras 5 linhas dos dados Brutos (cm) ---")
    for i in range(5):
        print(f"Amostra {i+1}: {dados_brutos[i]}")
    print("-" * 80)

    print("--- Primeiras 5 linhas dos dados Normalizados Min-Max [0 a 1] ---")
    for i in range(5):
        amostra_fmt = []
        for val in dados_normalizados[i]:
            amostra_fmt.append(round(float(val), 4))
            
        print(f"Amostra {i+1}: {amostra_fmt}")
    print("=" * 80)

    # Execução do K-Means de K=1 até K=6
    for item in valores_k:
        print("\n" + "=" * 80)
        print(f"                            AVALIAÇÃO PARA K = {item}")
        print("=" * 80)

        # Dados Brutos
        modelo_b, met_b = executar_experimento_hard(k=item, dados=dados_brutos, target_real=target_real)
        print("\n[HARDCORE - DADOS BRUTOS]")
        print(f"  WCSS/Inércia   : {met_b['wcss']:.4f}")
        print(f"  Silhouette     : {met_b['silhouette']:.4f}")
        print(f"  ARI            : {met_b['ari']:.4f}")
        print(f"  NMI            : {met_b['nmi']:.4f}")
        print(f"  Tempo (ms)     : {met_b['tempo_ms']:.4f}")
        print(f"  Pico RAM (KB)  : {met_b['memoria_pico_kb']:.4f}")

        # Salva métricas e o modelo dos dados brutos
        wcss_brutos.append(met_b['wcss'])
        silhouette_brutos.append(met_b['silhouette'])
        modelos_brutos[item] = modelo_b

        print("-" * 80)

        # Dados Normalizados
        modelo_n, met_n = executar_experimento_hard(k=item, dados=dados_normalizados, target_real=target_real)
        print("\n[HARDCORE - NORMALIZADO MIN-MAX]")
        print(f"  WCSS/Inércia   : {met_n['wcss']:.4f}")
        print(f"  Silhouette     : {met_n['silhouette']:.4f}")
        print(f"  ARI            : {met_n['ari']:.4f}")
        print(f"  NMI            : {met_n['nmi']:.4f}")
        print(f"  Tempo (ms)     : {met_n['tempo_ms']:.4f}")
        print(f"  Pico RAM (KB)  : {met_n['memoria_pico_kb']:.4f}")

        # Salva métricas e o modelo dos dados normalizados
        wcss_normalizados.append(met_n['wcss'])
        silhouette_normalizados.append(met_n['silhouette'])
        modelos_norm[item] = modelo_n

        print("=" * 80)


    print("\n>>> GERANDO GRÁFICOS PARA DADOS BRUTOS...")
    
    # Cotovelo (WCSS)
    plotar_metodo_cotovelo(valores_k, wcss_brutos)
    
    # Silhouette
    plotar_silhouette_por_k(valores_k, silhouette_brutos)
    
    # PCA K=3
    plotar_clusters_2d_pca(
        X=dados_brutos,
        labels=modelos_brutos[3].labels,
        centroides=modelos_brutos[3].centroides,
        k=3,
        titulo="K-Means (Dados Brutos)"
    )
    
    # PCA K=5
    plotar_clusters_2d_pca(
        X=dados_brutos,
        labels=modelos_brutos[5].labels,
        centroides=modelos_brutos[5].centroides,
        k=5,
        titulo="K-Means (Dados Brutos)"
    )


    print("\n>>> GERANDO GRÁFICOS PARA DADOS NORMALIZADOS...")
    
    # Cotovelo (WCSS)
    plotar_metodo_cotovelo(valores_k, wcss_normalizados)
    
    # Silhouette
    plotar_silhouette_por_k(valores_k, silhouette_normalizados)
    
    # PCA K=3
    plotar_clusters_2d_pca(
        X=dados_normalizados,
        labels=modelos_norm[3].labels,
        centroides=modelos_norm[3].centroides,
        k=3,
        titulo="K-Means (Dados Normalizados)"
    )
    
    # PCA K=5
    plotar_clusters_2d_pca(
        X=dados_normalizados,
        labels=modelos_norm[5].labels,
        centroides=modelos_norm[5].centroides,
        k=5,
        titulo="K-Means (Dados Normalizados)"
    )

    # Matrizes de contingencias
    print("\n" + "=" * 80)
    print("      MATRIZ DE CONTINGÊNCIA - CRUZAMENTO COM AS ESPÉCIES REAIS (K=3 Brutos)")
    print("=" * 80)
    tabela_cruzada_brutos = analisar_distribuicao_classes_por_cluster(
        modelos_brutos[3].labels, target_real, nomes_classes
    )
    print(tabela_cruzada_brutos)
    print("=" * 80)

    print("\n" + "=" * 80)
    print("      MATRIZ DE CONTINGÊNCIA - CRUZAMENTO COM AS ESPÉCIES REAIS (K=3 Normalizado)")
    print("=" * 80)
    tabela_cruzada_norm = analisar_distribuicao_classes_por_cluster(modelos_norm[3].labels, target_real, nomes_classes)
    print(tabela_cruzada_norm)
    print("=" * 80)
