import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Importa diretamente as funções e as variáveis de dados dos arquivos externos
from knn_hard import executar_experimento_hard, X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, nomes_classes
from knn_sk import executar_experimento_sk

# 3 EXECUÇÕES POR CENÁRIO
print("\n" + "="*80)
print("--- Iniciando Coleta de Dados e Métricas Comparativas ---")
print("="*80)

valores_k = [1, 3, 5, 7]
REPETICOES = 3
resultados = []

for k in valores_k:
    for cenario, xtr, xte in [("Bruto", X_train, X_test), ("Normalizado", X_train_scaled, X_test_scaled)]:
        
        # Chama a função do script hardcore
        tempos_hard, mems_hard, accs_hard, precs_hard, recs_hard = [], [], [], [], []
        for _ in range(REPETICOES):
            res_h = executar_experimento_hard(k, xtr, xte, y_train, y_test)
            tempos_hard.append(res_h['Tempo_s'])
            mems_hard.append(res_h['Memoria_KB'])
            accs_hard.append(res_h['Acuracia_perc'])
            precs_hard.append(res_h['Precisao_perc'])
            recs_hard.append(res_h['Recall_perc'])

        resultados.append({
            'K': k, 'Cenario': cenario, 'Algoritmo': 'Hardcore',
            'Tempo_Medio_s': np.mean(tempos_hard),
            'Memoria_KB': np.mean(mems_hard),
            'Acuracia_perc': np.mean(accs_hard),
            'Precisao_perc': np.mean(precs_hard),
            'Recall_perc': np.mean(recs_hard),
            'Matriz': res_h['Matriz']
        })

        # Chama a função do script sklearn
        tempos_sk, mems_sk, accs_sk, precs_sk, recs_sk = [], [], [], [], []
        for _ in range(REPETICOES):
            res_s = executar_experimento_sk(k, xtr, xte, y_train, y_test)
            tempos_sk.append(res_s['Tempo_s'])
            mems_sk.append(res_s['Memoria_KB'])
            accs_sk.append(res_s['Acuracia_perc'])
            precs_sk.append(res_s['Precisao_perc'])
            recs_sk.append(res_s['Recall_perc'])

        resultados.append({
            'K': k, 'Cenario': cenario, 'Algoritmo': 'Scikit-Learn',
            'Tempo_Medio_s': np.mean(tempos_sk),
            'Memoria_KB': np.mean(mems_sk),
            'Acuracia_perc': np.mean(accs_sk),
            'Precisao_perc': np.mean(precs_sk),
            'Recall_perc': np.mean(recs_sk),
            'Matriz': res_s['Matriz']
        })

df_res = pd.DataFrame(resultados)

# Exibe resumo
print("\n" + "="*80)
print("TABELA RESUMO DOS EXPERIMENTOS")
print("="*80)
print(df_res[['K', 'Algoritmo', 'Cenario', 'Acuracia_perc', 'Tempo_Medio_s', 'Memoria_KB']])

# Geração dos gráficos
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

x = np.arange(len(valores_k))
largura = 0.35
df_bruto = df_res[df_res['Cenario'] == 'Bruto']

# Gráfico 1: Tempo de Execução
hard_times = df_bruto[df_bruto['Algoritmo'] == 'Hardcore']['Tempo_Medio_s'].values
sk_times = df_bruto[df_bruto['Algoritmo'] == 'Scikit-Learn']['Tempo_Medio_s'].values

plt.figure(figsize=(8, 4.5))
plt.bar(x - largura/2, hard_times, largura, label='Hardcore', color='#e74c3c')
plt.bar(x + largura/2, sk_times, largura, label='Scikit-Learn', color='#3498db')
plt.yscale('log')
plt.title('Comparação de Tempo de Execução (Escala Logarítmica)', fontsize=12, fontweight='bold')
plt.xlabel('Valor de K')
plt.ylabel('Tempo (segundos)')
plt.xticks(x, [f'K={k}' for k in valores_k])
plt.grid(True, which="both", ls=":", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig('graf_comparativo_tempo.png', dpi=300)
plt.close()

# Gráfico 2: Uso de Memória
hard_mem = df_bruto[df_bruto['Algoritmo'] == 'Hardcore']['Memoria_KB'].values
sk_mem = df_bruto[df_bruto['Algoritmo'] == 'Scikit-Learn']['Memoria_KB'].values

plt.figure(figsize=(8, 4.5))
plt.bar(x - largura/2, hard_mem, largura, label='Hardcore', color='#2ecc71')
plt.bar(x + largura/2, sk_mem, largura, label='Scikit-Learn', color='#9b59b6')
plt.title('Consumo de Memória Pico por Algoritmo (KB)', fontsize=12, fontweight='bold')
plt.xlabel('Valor de K')
plt.ylabel('Memória (KB)')
plt.xticks(x, [f'K={k}' for k in valores_k])
plt.grid(True, axis='y', ls=":", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig('graf_comparativo_memoria.png', dpi=300)
plt.close()

# Gráfico 3: Impacto da Normalização
df_sk = df_res[df_res['Algoritmo'] == 'Scikit-Learn']
acc_bruto = df_sk[df_sk['Cenario'] == 'Bruto']['Acuracia_perc'].values
acc_norm = df_sk[df_sk['Cenario'] == 'Normalizado']['Acuracia_perc'].values

plt.figure(figsize=(8, 4.5))
plt.plot(valores_k, acc_bruto, marker='o', linewidth=2, label='Dados Brutos', color='#e67e22')
plt.plot(valores_k, acc_norm, marker='s', linestyle='--', linewidth=2, label='Dados Normalizados', color='#1abc9c')
plt.title('Impacto da Normalização Min-Max na Acurácia por Valor de K', fontsize=12, fontweight='bold')
plt.xlabel('Valor de K')
plt.ylabel('Acurácia (%)')
plt.ylim(85, 102)
plt.xticks(valores_k)
plt.grid(True, ls=":", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig('graf_impacto_normalizacao.png', dpi=300)
plt.close()

# Gráfico 4: Matriz de Confusão (K=5)
matriz_norm = df_res[(df_res['K']==5) & (df_res['Cenario']=='Normalizado') & (df_res['Algoritmo']=='Scikit-Learn')]['Matriz'].values[0]

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(matriz_norm, cmap='Blues')
plt.colorbar(im)
ax.set_xticks(np.arange(len(nomes_classes)))
ax.set_yticks(np.arange(len(nomes_classes)))
ax.set_xticklabels(nomes_classes)
ax.set_yticklabels(nomes_classes)

for i in range(len(nomes_classes)):
    for j in range(len(nomes_classes)):
        val = matriz_norm[i, j]
        cor_texto = "white" if val > (matriz_norm.max() / 2) else "black"
        ax.text(j, i, str(val), ha="center", va="center", color=cor_texto, fontweight='bold')

ax.set_title('Matriz de Confusão (K=5 - Normalizado)', fontsize=12, fontweight='bold')
ax.set_xlabel('Classe Prevista')
ax.set_ylabel('Classe Real')
plt.tight_layout()
plt.savefig('graf_matrizes_confusao.png', dpi=300)
plt.close()

# Tabela Comparativa Matricial
print("\n" + "="*80)
print("--- MATRIZ COMPARATIVA FINAL (MÉDIAS GERAIS) ---")
print("="*80)

# Cria a matriz com Algoritmo + Cenário nas colunas e Métricas nas linhas
tabela_matriz = df_res.pivot_table(
    index=['Algoritmo', 'Cenario'],
    values=['Acuracia_perc', 'Precisao_perc', 'Recall_perc', 'Tempo_Medio_s', 'Memoria_KB']
).T

# Renomeia as colunas para o formato "Algoritmo (Cenário)"
novas_colunas = []
for alg, cen in tabela_matriz.columns:
    # Define o nome do algoritmo
    if "Hardcore" in alg:
        nome_alg = "Hardcore"
    else:
        nome_alg = "Scikit-Learn"
        
    # Formata e adiciona na nova lista
    novas_colunas.append(f"{nome_alg} ({cen})")

tabela_matriz.columns = novas_colunas

# Aplica as formatações específicas linha por linha
tabela_formatada = pd.DataFrame(index=tabela_matriz.index, columns=tabela_matriz.columns)

for col in tabela_matriz.columns:
    tabela_formatada.loc['Acuracia_perc', col] = f"{tabela_matriz.loc['Acuracia_perc', col]:.2f}%"
    tabela_formatada.loc['Precisao_perc', col] = f"{tabela_matriz.loc['Precisao_perc', col]:.2f}%"
    tabela_formatada.loc['Recall_perc', col] = f"{tabela_matriz.loc['Recall_perc', col]:.2f}%"
    # Converte segundos para milissegundos multiplicando por 1000
    tabela_formatada.loc['Tempo_Medio_s', col] = f"{tabela_matriz.loc['Tempo_Medio_s', col] * 1000:.2f} ms"
    tabela_formatada.loc['Memoria_KB', col] = f"{tabela_matriz.loc['Memoria_KB', col]:.2f} KB"

# Renomeia os índices das métricas para uma exibição amigável
tabela_formatada = tabela_formatada.rename(index={
    'Acuracia_perc': 'Acurácia',
    'Precisao_perc': 'Precisão',
    'Recall_perc': 'Recall',
    'Tempo_Medio_s': 'Tempo Médio',
    'Memoria_KB': 'Memória Pico'
})

# Exibe a matriz formatada
print(tabela_formatada.to_string())
print("="*80)

print("\nExecução concluída!")