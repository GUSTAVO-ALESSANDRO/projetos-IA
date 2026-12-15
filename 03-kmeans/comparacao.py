import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Importa diretamente as funções e variáveis dos seus scripts externos
from kmeans_hard import executar_experimento_hard, dados_brutos, dados_normalizados, nomes_classes
from kmeans_sk import executar_experimento_sk
from sklearn.datasets import load_iris

from scipy.optimize import linear_sum_assignment
from sklearn.metrics import confusion_matrix

iris = load_iris()
target_real = iris.target

print("\n" + "="*80)
print("--- Iniciando Coleta de Dados e Métricas Comparativas K-Means ---")
print("="*80)

valores_k = list(range(1, 7))  # K de 1 a 6
REPETICOES = 3
resultados = []

for k in valores_k:
    for cenario, dados in [("Bruto", dados_brutos), ("Normalizado", dados_normalizados)]:
        
        # --- Execução do K-Means Hardcore ---
        wcss_h, sil_h, ari_h, nmi_h, tempos_h, mems_h = [], [], [], [], [], []
        for _ in range(REPETICOES):
            mod_h, met_h = executar_experimento_hard(k, dados, target_real)
            wcss_h.append(met_h['wcss'])
            sil_h.append(met_h['silhouette'])
            ari_h.append(met_h['ari'])
            nmi_h.append(met_h['nmi'])
            tempos_h.append(met_h['tempo_ms'])
            mems_h.append(met_h['memoria_pico_kb'])

        resultados.append({
            'K': k, 'Cenario': cenario, 'Algoritmo': 'Hardcore',
            'WCSS': np.mean(wcss_h),
            'Silhouette': np.mean(sil_h),
            'ARI': np.mean(ari_h),
            'NMI': np.mean(nmi_h),
            'Tempo_ms': np.mean(tempos_h),
            'Memoria_KB': np.mean(mems_h),
            'Modelo': mod_h
        })

        # --- Execução do K-Means Scikit-Learn ---
        wcss_sk, sil_sk, ari_sk, nmi_sk, tempos_sk, mems_sk = [], [], [], [], [], []
        for _ in range(REPETICOES):
            mod_sk, met_sk = executar_experimento_sk(k, dados, target_real)
            wcss_sk.append(met_sk['wcss'])
            sil_sk.append(met_sk['silhouette'])
            ari_sk.append(met_sk['ari'])
            nmi_sk.append(met_sk['nmi'])
            tempos_sk.append(met_sk['tempo_ms'])
            mems_sk.append(met_sk['memoria_pico_kb'])

        resultados.append({
            'K': k, 'Cenario': cenario, 'Algoritmo': 'Scikit-Learn',
            'WCSS': np.mean(wcss_sk),
            'Silhouette': np.mean(sil_sk),
            'ARI': np.mean(ari_sk),
            'NMI': np.mean(nmi_sk),
            'Tempo_ms': np.mean(tempos_sk),
            'Memoria_KB': np.mean(mems_sk),
            'Modelo': mod_sk
        })

df_res = pd.DataFrame(resultados)

# Exibe resumo inicial
print("\n" + "="*80)
print("TABELA RESUMO DOS EXPERIMENTOS K-MEANS")
print("="*80)
print(df_res[['K', 'Algoritmo', 'Cenario', 'WCSS', 'Silhouette', 'ARI', 'NMI', 'Tempo_ms', 'Memoria_KB']])

# Configurações de estilo dos gráficos
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

x = np.arange(len(valores_k))
largura = 0.35
df_bruto = df_res[df_res['Cenario'] == 'Bruto']

# Gráfico de tempo de execução
hard_times = df_bruto[df_bruto['Algoritmo'] == 'Hardcore']['Tempo_ms'].values
sk_times = df_bruto[df_bruto['Algoritmo'] == 'Scikit-Learn']['Tempo_ms'].values

plt.figure(figsize=(8, 4.5))
plt.bar(x - largura/2, hard_times, largura, label='Hardcore', color='#e74c3c')
plt.bar(x + largura/2, sk_times, largura, label='Scikit-Learn', color='#3498db')
plt.yscale('log')
plt.title('K-Means: Comparação de Tempo de Execução (Escala Logarítmica)', fontsize=12, fontweight='bold')
plt.xlabel('Valor de K')
plt.ylabel('Tempo (milissegundos)')
plt.xticks(x, [f'K={k}' for k in valores_k])
plt.grid(True, which="both", ls=":", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.show()

# Gráfico de uso de memória
hard_mem = df_bruto[df_bruto['Algoritmo'] == 'Hardcore']['Memoria_KB'].values
sk_mem = df_bruto[df_bruto['Algoritmo'] == 'Scikit-Learn']['Memoria_KB'].values

plt.figure(figsize=(8, 4.5))
plt.bar(x - largura/2, hard_mem, largura, label='Hardcore', color='#2ecc71')
plt.bar(x + largura/2, sk_mem, largura, label='Scikit-Learn', color='#9b59b6')
plt.title('K-Means: Consumo de Memória Pico por Algoritmo (KB)', fontsize=12, fontweight='bold')
plt.xlabel('Valor de K')
plt.ylabel('Memória (KB)')
plt.xticks(x, [f'K={k}' for k in valores_k])
plt.grid(True, axis='y', ls=":", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.show()

# Gráfico, método do cotovelo e silhouette, vrifica o impacto da normalização
df_sk = df_res[df_res['Algoritmo'] == 'Scikit-Learn']
sil_bruto = df_sk[df_sk['Cenario'] == 'Bruto']['Silhouette'].values
sil_norm = df_sk[df_sk['Cenario'] == 'Normalizado']['Silhouette'].values

plt.figure(figsize=(8, 4.5))
plt.plot(valores_k, sil_bruto, marker='o', linewidth=2, label='Dados Brutos', color='#e67e22')
plt.plot(valores_k, sil_norm, marker='s', linestyle='--', linewidth=2, label='Dados Normalizados', color='#1abc9c')
plt.title('Impacto da Normalização Min-Max no Silhouette Score por K', fontsize=12, fontweight='bold')
plt.xlabel('Valor de K')
plt.ylabel('Silhouette Score Médio')
plt.xticks(valores_k)
plt.grid(True, ls=":", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.show()

# Gráfico matrizes de contingência cruzada (K=3)
cenarios_k3 = [
    ('Scikit-Learn', 'Bruto'),
    ('Scikit-Learn', 'Normalizado'),
    ('Hardcore', 'Bruto'),
    ('Hardcore', 'Normalizado')
]

fig, axes = plt.subplots(2, 2, figsize=(11, 9))
axes = axes.flatten()

for idx, (alg, cen) in enumerate(cenarios_k3):
    df_k3 = df_res[(df_res['K'] == 3) & (df_res['Cenario'] == cen) & (df_res['Algoritmo'] == alg)]
    modelo = df_k3['Modelo'].values[0]
    
    # Extrai os rótulos preditos
    if hasattr(modelo, 'labels_'):
        labels_pred = modelo.labels_
    elif hasattr(modelo, 'rotulos'):
        labels_pred = modelo.rotulos
    elif hasattr(modelo, 'labels'):
        labels_pred = modelo.labels
    elif isinstance(modelo, dict) and 'rotulos' in modelo:
        labels_pred = modelo['rotulos']
    elif isinstance(modelo, dict) and 'labels' in modelo:
        labels_pred = modelo['labels']
    else:
        raise AttributeError(f"Não foi possível extrair os rótulos do modelo '{alg}'.")

    # matriz de contingência original
    cm = confusion_matrix(target_real, labels_pred)

    # reordenação para alinhar a diagonal principal
    row_ind, col_ind = linear_sum_assignment(-cm)
    
    # Cria o mapa de permutação de rótulos
    mapa_rotulos = {col: row for row, col in zip(row_ind, col_ind)}
    labels_alinhados = np.array([mapa_rotulos.get(label, label) for label in labels_pred])

    # tabela de contingência reordenada
    df_analise = pd.DataFrame({
        'Cluster': labels_alinhados, 
        'Especie': [nomes_classes[i] for i in target_real]
    })
    tabela_contingencia = pd.crosstab(df_analise['Cluster'], df_analise['Especie']).values

    ax = axes[idx]
    im = ax.imshow(tabela_contingencia, cmap='YlGnBu')
    
    ax.set_xticks(np.arange(len(nomes_classes)))
    ax.set_yticks(np.arange(3))
    ax.set_xticklabels(nomes_classes)
    ax.set_yticklabels(['Cluster 0 (Setosa)', 'Cluster 1 (Versicolor)', 'Cluster 2 (Virginica)'])

    for i in range(3):
        for j in range(len(nomes_classes)):
            val = tabela_contingencia[i, j]
            cor_texto = "white" if val > (tabela_contingencia.max() / 2) else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=cor_texto, fontweight='bold')

    ax.set_title(f'{alg} - {cen}', fontsize=11, fontweight='bold')
    ax.set_xlabel('Espécie Real')
    ax.set_ylabel('Cluster Reordenado')

fig.suptitle('Matrizes de Contingência Cruzada (K=3) - Alinhadas na Diagonal', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# Tabela comparativa final
print("\n" + "="*80)
print("--- MATRIZ COMPARATIVA FINAL (MÉDIAS GERAIS K-MEANS) ---")
print("="*80)

tabela_matriz = df_res.pivot_table(
    index=['Algoritmo', 'Cenario'],
    values=['WCSS', 'Silhouette', 'ARI', 'NMI', 'Tempo_ms', 'Memoria_KB']
).T

novas_colunas = []
for alg, cen in tabela_matriz.columns:
    nome_alg = "Hardcore" if "Hardcore" in alg else "Scikit-Learn"
    novas_colunas.append(f"{nome_alg} ({cen})")

tabela_matriz.columns = novas_colunas

tabela_formatada = pd.DataFrame(index=tabela_matriz.index, columns=tabela_matriz.columns)

for col in tabela_matriz.columns:
    tabela_formatada.loc['WCSS', col] = f"{tabela_matriz.loc['WCSS', col]:.2f}"
    tabela_formatada.loc['Silhouette', col] = f"{tabela_matriz.loc['Silhouette', col]:.4f}"
    tabela_formatada.loc['ARI', col] = f"{tabela_matriz.loc['ARI', col]:.4f}"
    tabela_formatada.loc['NMI', col] = f"{tabela_matriz.loc['NMI', col]:.4f}"
    tabela_formatada.loc['Tempo_ms', col] = f"{tabela_matriz.loc['Tempo_ms', col]:.2f} ms"
    tabela_formatada.loc['Memoria_KB', col] = f"{tabela_matriz.loc['Memoria_KB', col]:.2f} KB"

tabela_formatada = tabela_formatada.rename(index={
    'WCSS': 'Inércia (WCSS)',
    'Silhouette': 'Silhouette Score',
    'ARI': 'Adjusted Rand Index (ARI)',
    'NMI': 'Normalized Mutual Info (NMI)',
    'Tempo_ms': 'Tempo Médio',
    'Memoria_KB': 'Memória Pico'
})

print(tabela_formatada.to_string())
print("="*80)

print("\nExecução e exibição dos gráficos de K-Means concluídas com sucesso!")