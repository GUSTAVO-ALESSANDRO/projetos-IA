import pandas as pd
import matplotlib.pyplot as plt
import time
import tracemalloc
import numpy as np

from sklearn.datasets import load_iris
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans as SklearnKMeans

# Carrega a base de dados Iris
iris = load_iris()

# Mapeamento dos nomes reais das espécies de flores
nomes_classes = list(iris.target_names)

# Estrutura em DataFrame do Pandas
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)

# Substitui o numero do target pelo nome real da flor na visualização
df['target'] = iris.target_names[iris.target]

# Converte direto os dados do iris em listas nativas do Python
dados_brutos = iris.data.tolist()

# Instancia o Min-Max Scaler
scaler = MinMaxScaler()

# Normaliza os dados
dados_normalizados = scaler.fit_transform(dados_brutos)

# Métricas

def calcular_wcss(modelo):
    # No Scikit-Learn, a soma dos quadrados dentro dos clusters (WCSS/Inércia) é fornecida nativamente
    return float(modelo.inertia_)


def calcular_silhouette_score(X, labels):
    # Se o número de clusters únicos for menor que 2 (ex: k=1), o Silhouette Score não pode ser calculado.
    if len(set(labels)) < 2:
        return -1.0

    return float(silhouette_score(X, labels))


def calcular_metrica_ari(target_real, labels_preditos):
    return float(adjusted_rand_score(target_real, labels_preditos))


def calcular_metrica_nmi(target_real, labels_preditos):
    return float(normalized_mutual_info_score(target_real, labels_preditos))


def calcular_metodos_avaliacao(modelo, X, target_real=None):
    wcss = calcular_wcss(modelo)
    silhouette = calcular_silhouette_score(X, modelo.labels_)

    resultado = {"wcss": wcss, "silhouette": silhouette}

    if target_real is not None:
        resultado["ari"] = calcular_metrica_ari(target_real, modelo.labels_)
        resultado["nmi"] = calcular_metrica_nmi(target_real, modelo.labels_)

    return resultado


# Visualização

def plotar_metodo_cotovelo(valores_k, lista_wcss):
    plt.figure(figsize=(8, 5))
    plt.plot(valores_k, lista_wcss, marker="o", linestyle="--", color="b")
    plt.title("Método do Cotovelo (Elbow Method) - Scikit-Learn")
    plt.xlabel("Número de Clusters (K)")
    plt.ylabel("Inércia / WCSS")
    plt.xticks(valores_k)
    plt.grid(True)
    plt.show()


def plotar_silhouette_por_k(valores_k, lista_silhouette):
    plt.figure(figsize=(8, 5))
    plt.plot(valores_k, lista_silhouette, marker="s", linestyle="-", color="g")
    plt.title("Silhouette Score por Número de Clusters (K) - Scikit-Learn")
    plt.xlabel("Número de Clusters (K)")
    plt.ylabel("Silhouette Score Médio")
    plt.xticks(valores_k)
    plt.grid(True)
    plt.show()


def plotar_clusters_2d_pca(X, labels, centroides, k, titulo="Clusters K-Means em 2D (PCA) - Scikit-Learn"):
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

    # Separa as legendas de Clusters e Centróides em dois blocos à direita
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

def executar_experimento_sk(k, dados, target_real=None, max_iter=300, random_state=77):
    tracemalloc.start()
    tempo_inicio = time.perf_counter()

    # Instancia e treina o modelo K-Means do Scikit-Learn
    modelo = SklearnKMeans(
        n_clusters=k, 
        init='random', 
        n_init=1, 
        algorithm='lloyd', 
        max_iter=max_iter, 
        random_state=random_state
    )
    modelo.fit(dados)

    tempo_fim = time.perf_counter()
    _, memoria_pico = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    metricas = calcular_metodos_avaliacao(modelo, dados, target_real)

    metricas["tempo_ms"] = (tempo_fim - tempo_inicio) * 1000
    metricas["memoria_pico_kb"] = memoria_pico / 1024

    return modelo, metricas


def analisar_distribuicao_classes_por_cluster(labels_preditos, target_real, nomes_classes):
    especies_reais = [nomes_classes[idx] for idx in target_real]

    df_analise = pd.DataFrame({"Cluster_Predito": labels_preditos, "Especie_Real": especies_reais})

    tabela_contingencia = pd.crosstab(
        df_analise["Cluster_Predito"],
        df_analise["Especie_Real"],
        margins=True,
        margins_name="Total",
    )

    return tabela_contingencia


# Execução isolada
if __name__ == "__main__":
    valores_k = list(range(1, 7))

    wcss_brutos = []
    silhouette_brutos = []
    
    wcss_normalizados = []
    silhouette_normalizados = []

    modelos_brutos = {}
    modelos_norm = {}

    target_real = iris.target

    print("=" * 80)
    print("--- Primeiras 5 linhas do Dataset ---")
    print(df.head())
    print("=" * 80)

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

    # Execução do K-Means do Sklearn de K=1 até K=6
    for item in valores_k:
        print("\n" + "=" * 80)
        print(f"                            AVALIAÇÃO SKLEARN PARA K = {item}")
        print("=" * 80)

        # Dados Brutos
        modelo_b, met_b = executar_experimento_sk(k=item, dados=dados_brutos, target_real=target_real)
        print("\n[SKLEARN - DADOS BRUTOS]")
        print(f"  WCSS/Inércia   : {met_b['wcss']:.4f}")
        print(f"  Silhouette     : {met_b['silhouette']:.4f}")
        print(f"  ARI            : {met_b['ari']:.4f}")
        print(f"  NMI            : {met_b['nmi']:.4f}")
        print(f"  Tempo (ms)     : {met_b['tempo_ms']:.4f}")
        print(f"  Pico RAM (KB)  : {met_b['memoria_pico_kb']:.4f}")

        wcss_brutos.append(met_b['wcss'])
        silhouette_brutos.append(met_b['silhouette'])
        modelos_brutos[item] = modelo_b

        print("-" * 80)

        # Dados Normalizados
        modelo_n, met_n = executar_experimento_sk(k=item, dados=dados_normalizados, target_real=target_real)
        print("\n[SKLEARN - NORMALIZADO MIN-MAX]")
        print(f"  WCSS/Inércia   : {met_n['wcss']:.4f}")
        print(f"  Silhouette     : {met_n['silhouette']:.4f}")
        print(f"  ARI            : {met_n['ari']:.4f}")
        print(f"  NMI            : {met_n['nmi']:.4f}")
        print(f"  Tempo (ms)     : {met_n['tempo_ms']:.4f}")
        print(f"  Pico RAM (KB)  : {met_n['memoria_pico_kb']:.4f}")

        wcss_normalizados.append(met_n['wcss'])
        silhouette_normalizados.append(met_n['silhouette'])
        modelos_norm[item] = modelo_n

        print("=" * 80)

    print("\n>>> GERANDO GRÁFICOS PARA DADOS BRUTOS...")
    plotar_metodo_cotovelo(valores_k, wcss_brutos)
    plotar_silhouette_por_k(valores_k, silhouette_brutos)
    
    plotar_clusters_2d_pca(
        X=dados_brutos,
        labels=modelos_brutos[3].labels_,
        centroides=modelos_brutos[3].cluster_centers_,
        k=3,
        titulo="K-Means Sklearn (Dados Brutos)"
    )
    
    plotar_clusters_2d_pca(
        X=dados_brutos,
        labels=modelos_brutos[5].labels_,
        centroides=modelos_brutos[5].cluster_centers_,
        k=5,
        titulo="K-Means Sklearn (Dados Brutos)"
    )

    print("\n>>> GERANDO GRÁFICOS PARA DADOS NORMALIZADOS...")
    plotar_metodo_cotovelo(valores_k, wcss_normalizados)
    plotar_silhouette_por_k(valores_k, silhouette_normalizados)
    
    plotar_clusters_2d_pca(
        X=dados_normalizados,
        labels=modelos_norm[3].labels_,
        centroides=modelos_norm[3].cluster_centers_,
        k=3,
        titulo="K-Means Sklearn (Dados Normalizados)"
    )
    
    plotar_clusters_2d_pca(
        X=dados_normalizados,
        labels=modelos_norm[5].labels_,
        centroides=modelos_norm[5].cluster_centers_,
        k=5,
        titulo="K-Means Sklearn (Dados Normalizados)"
    )

    print("\n" + "=" * 80)
    print("      MATRIZ DE CONTINGÊNCIA - CRUZAMENTO COM AS ESPÉCIES REAIS (K=3 Brutos)")
    print("=" * 80)
    tabela_cruzada_brutos = analisar_distribuicao_classes_por_cluster(
        modelos_brutos[3].labels_, target_real, nomes_classes
    )
    print(tabela_cruzada_brutos)
    print("=" * 80)

    print("\n" + "=" * 80)
    print("      MATRIZ DE CONTINGÊNCIA - CRUZAMENTO COM AS ESPÉCIES REAIS (K=3 Normalizado)")
    print("=" * 80)
    tabela_cruzada_norm = analisar_distribuicao_classes_por_cluster(
        modelos_norm[3].labels_, target_real, nomes_classes
    )
    print(tabela_cruzada_norm)
    print("=" * 80)