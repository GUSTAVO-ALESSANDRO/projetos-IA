import pandas as pd
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import time
import tracemalloc 

# Carrega a base de dados Wine
wine = load_wine()

# Mapeamento dos nomes reais das classes de vinhos
nomes_classes = list(wine.target_names)

# Estrutura em DataFrame do Pandas
df = pd.DataFrame(data=wine.data, columns=wine.feature_names)
# Substitui o numero do target pelo nome real do vinho na visualização
df['target'] = [nomes_classes[i] for i in wine.target]

# Converte direto os dados do wine em listas nativas do Python
X = []
for linha in wine.data:
    # Cria uma nova lista para cada linha convertendo os valores
    linha_convertida = []
    for val in linha:
        linha_convertida.append(float(val))
    
    # Adiciona a linha pronta na lista principal X
    X.append(linha_convertida)

y = list(wine.target)


# Separa em conjunto de Treino (70%) e Teste (30%)
X_train, X_test, y_train, y_test = train_test_split( 
    X, y, test_size=0.30,
    random_state=42, stratify=y)

# Instancia o Min-Max Scaler
scaler = MinMaxScaler()

# Ajusta no treino e transforma os dados de treino
X_train_scaled = scaler.fit_transform(X_train)

# Transforma os dados de teste usando a base de conhecimento do treino
X_test_scaled = scaler.transform(X_test)

# Converte os resultados do scaler diretamente para listas nativas do Python
X_train_scaled = X_train_scaled.tolist()
X_test_scaled = X_test_scaled.tolist()

def plot_curva_aprendizado(erros_bruto, erros_norm):
    plt.figure(figsize=(10, 5))
    plt.plot(erros_bruto, label='Dados Brutos', color='red', alpha=0.8)
    plt.plot(erros_norm, label='Dados Normalizados', color='blue', alpha=0.8)
    plt.title('Taxa de Aprendizado / Perda por Época (MLPClassifier SKLearn)')
    plt.xlabel('Épocas')
    plt.ylabel('Perda (Loss)')
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_matrizes_confusao(y_real, y_pred_bruto, y_pred_norm, classes):
    cm_bruto = confusion_matrix(y_real, y_pred_bruto)
    cm_norm = confusion_matrix(y_real, y_pred_norm)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    disp_bruto = ConfusionMatrixDisplay(confusion_matrix=cm_bruto, display_labels=classes)
    disp_bruto.plot(ax=axes[0], cmap='Reds', colorbar=False)
    axes[0].set_title('Matriz de Confusão - Dados Brutos')
    axes[0].set_xlabel('Classe Prevista')
    axes[0].set_ylabel('Classe Real')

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
    plt.title('Comparativo de Desempenho: Dados Brutos vs. Normalizados (SKLearn)')
    plt.xticks(x, metricas)
    plt.ylim(0, 1.1)
    
    for i in range(len(metricas)):
        plt.text(x[i] - largura/2, valores_bruto[i] + 0.02, f"{valores_bruto[i]:.2f}", ha='center')
        plt.text(x[i] + largura/2, valores_norm[i] + 0.02, f"{valores_norm[i]:.2f}", ha='center')

    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()

def executar_experimento_sk(arquitetura, X_tr, X_te, y_tr, y_te):
    tracemalloc.start()
    inicio = time.perf_counter()
    
    # Instancia o MLPClassifier do Scikit-Learn
    modelo = MLPClassifier(
        hidden_layer_sizes=arquitetura, 
        solver='adam', 
        learning_rate_init=0.01, 
        max_iter=2000, 
        random_state=42
    )
    modelo.fit(X_tr, y_tr)
    y_pred = modelo.predict(X_te)
    
    tempo = time.perf_counter() - inicio
    _, mem_pico = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    return {
        'Arquitetura': arquitetura,
        'Algoritmo': 'MLPClassifier',
        'Tempo_s': tempo,
        'Memoria_KB': mem_pico / 1024,
        'Acuracia_perc': accuracy_score(y_te, y_pred) * 100,
        'Precisao_perc': precision_score(y_te, y_pred, average='macro', zero_division=0) * 100,
        'Recall_perc': recall_score(y_te, y_pred, average='macro', zero_division=0) * 100,
        'Matriz': confusion_matrix(y_te, y_pred),
        'y_pred': y_pred,
        'loss_curve': modelo.loss_curve_  # Extrai histórico de perda por época
    }


# Execução isolada caso rode este arquivo sozinho
if __name__ == "__main__":
    print("="*80)
    print("--- Primeiras 5 linhas do Dataset ---")
    print(df.head())
    print("="*80)

    print("\n" + "="*80)
    print("--- Divisão dos Dados ---")
    print(f"Total de amostras no Treino: {len(X_train)}")
    print(f"Total de amostras no Teste: {len(X_test)}")
    print(f"Dimensão de cada amostra: {len(X_train[0])} atributos")
    print("="*80)


    print("\nAvaliação de estatísticas de cada atributo:")
    print(df.describe())


    # Exibe as 5 primeiras linhas do treino SEM e COM normalização
    print("\n" + "="*80)
    print("--- Primeiras 5 linhas do Treino (Dados Brutos) ---")
    for i in range(5):
        atributos_formatados = []
        for v in X_train[i]:
            atributos_formatados.append(round(v, 2))
            
        nome_vinho = nomes_classes[y_train[i]]
        print(f"  Atributos: {atributos_formatados} | Classe: {nome_vinho}")

    print("-"*80)
    print("--- Primeiras 5 linhas do Treino (Normalizado Min-Max [0 a 1]) ---")
    for i in range(5):
        atributos_formatados = []
        for v in X_train_scaled[i]:
            atributos_formatados.append(round(v, 4))
            
        nome_vinho = nomes_classes[y_train[i]]
        print(f"  Atributos: {atributos_formatados} | Classe: {nome_vinho}")
    print("="*80)

    # Usa arquiteturas de camadas ocultas - (5, 2) = 2 camadas (5 e 2 neurônios)
    arq = (13, 25, 7, 3)
    print("\n" + "=" * 80)
    print(f"                    AVALIAÇÃO MLP SKLEARN PARA ARQUITETURA = {arq}")
    print("=" * 80)
    
    # AVALIAÇÃO DADOS BRUTOS
    res_b = executar_experimento_sk(arq, X_train, X_test, y_train, y_test)
    print(f"\n[MLP - DADOS BRUTOS]")
    print(f"Acurácia: {res_b['Acuracia_perc']:.2f}% | Precisão: {res_b['Precisao_perc']:.2f}% | Recall: {res_b['Recall_perc']:.2f}% | Tempo: {res_b['Tempo_s']:.5f}s | Memória: {res_b['Memoria_KB']:.2f} KB")
    print("\nDesempenho Detalhado por Vinho:")
    print(classification_report(y_test, res_b['y_pred'], target_names=nomes_classes, zero_division=0))
    
    print("-" * 80)
    
    # AVALIAÇÃO DADOS NORMALIZADOS 
    res_n = executar_experimento_sk(arq, X_train_scaled, X_test_scaled, y_train, y_test)
    print(f"\n[MLP - NORMALIZADO MIN-MAX]")
    print(f"Acurácia: {res_n['Acuracia_perc']:.2f}% | Precisão: {res_n['Precisao_perc']:.2f}% | Recall: {res_n['Recall_perc']:.2f}% | Tempo: {res_n['Tempo_s']:.5f}s | Memória: {res_n['Memoria_KB']:.2f} KB")
    print("\nDesempenho Detalhado por Vinho:")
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

    # Exibição dos 3 Gráficos Padronizados em lote
    plot_curva_aprendizado(res_b['loss_curve'], res_n['loss_curve'])
    plot_matrizes_confusao(y_test, res_b['y_pred'], res_n['y_pred'], nomes_classes)
    plot_comparativo_metricas(m_bruto, m_norm)