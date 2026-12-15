import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
import time
import tracemalloc

# Carrega a base de dados Iris
iris = load_iris()

# Mapeamento dos nomes reais das espécies de flores
nomes_classes = list(iris.target_names)

# Estrutura em DataFrame do Pandas
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
# Subtitui o numero do target pelo nome real da flor na visualização
df['target'] = [nomes_classes[i] for i in iris.target]

# Converte direto os dados do iris em listas nativas do Python
X = []
for linha in iris.data:
    X.append([float(val) for val in linha])

y = list(iris.target)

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


class Knn:
    # Construtor que inicializa o k=3 se não for passado no parametro
    def __init__(self, k=3):
        if k % 2 == 0:
            print(f"AVISO: O k={k} é um número par, pode gerar empate na predição")
        self.k = k
        self.X_train = []
        self.y_train = []


    def train(self, X, y):
        # O treino é armazenar os dados
        self.X_train = []
        for amostra in X:
            self.X_train.append(list(amostra))
        
        self.y_train = list(y)

    def predict(self, X_test):
        predicoes = []

        # Percorre cada flor de teste uma por uma
        for x in X_test:
            classe_prevista = self.prever_uma_amostra(x)
            predicoes.append(classe_prevista)

        return predicoes

    def prever_uma_amostra(self, x):
        pair_dist_classe = []

        # Calcula a distância a um item e adiciona a classe dele
        for i in range(len(self.X_train)):
            dist = self.distancia_euclidiana(x, self.X_train[i])
            classe = self.y_train[i]
            pair_dist_classe.append((dist, classe))

        # Ordena pelo primeiro elemento da tupla (distância)
        pair_dist_classe.sort()

        # Pega os K vizinhos mais próximos
        k_vizinhos = pair_dist_classe[:self.k]

        # Extrai as K classes mantendo a ordem de proximidade
        classes_vizinhos = []
        for dist, classe in k_vizinhos:
            classes_vizinhos.append(classe)

        # Conta a quantidade de vezes que a classe apareceu
        contagem = {}
        for classe in classes_vizinhos:
            if classe in contagem:
                contagem[classe] += 1
            else:
                contagem[classe] = 1

        # Encontra o maior número de votos
        maior_voto = -1
        for classe in contagem:
            if contagem[classe] > maior_voto:
                maior_voto = contagem[classe]

        # Descobre quais classes empataram com o maior número de votos
        classes_empatadas = []
        for classe in contagem:
            if contagem[classe] == maior_voto:
                classes_empatadas.append(classe)

        # Se houver apenas uma classe vencedora, retorna ela
        if len(classes_empatadas) == 1:
            return classes_empatadas[0]

        # Se houve empate, percorre a lista de vizinhos do mais próximo ao mais distante
        # e escolhe a primeira classe empatada que aparecer
        for classe in classes_vizinhos:
            if classe in classes_empatadas:
                return classe

    def distancia_euclidiana(self, item1, item2):
        soma_quadrados = 0

        # Percorre os atributos correspondentes dos dois itens
        for a, b in zip(item1, item2):
            soma_quadrados += (a - b) ** 2

        # Retorna a raiz quadrada da soma dos quadrados
        return soma_quadrados ** 0.5


def executar_experimento_hard(k, X_tr, X_te, y_tr, y_te):
    tracemalloc.start()
    inicio = time.perf_counter()
    
    modelo = Knn(k=k)
    modelo.train(X_tr, y_tr)
    y_pred = modelo.predict(X_te)
    
    tempo = time.perf_counter() - inicio
    _, mem_pico = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    return {
        'K': k,
        'Algoritmo': 'Hardcore (Manual)',
        'Tempo_s': tempo,
        'Memoria_KB': mem_pico / 1024,
        'Acuracia_perc': accuracy_score(y_te, y_pred) * 100,
        'Precisao_perc': precision_score(y_te, y_pred, average='weighted') * 100,
        'Recall_perc': recall_score(y_te, y_pred, average='weighted') * 100,
        'Matriz': confusion_matrix(y_te, y_pred),
        'y_pred': y_pred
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
    print(f"Dimensão de cada amostra: {len(X_train[0])} atributos (cm)")
    print("="*80)

    # Exibe as 5 primeiras linhas do treino SEM e COM normalização
    print("\n" + "="*80)

    print("--- Primeiras 5 linhas do Treino (Dados Brutos em cm) ---")
    for i in range(5):
        # Cria a lista formatada de forma bem explícita e tradicional
        atributos_formatados = []
        for v in X_train[i]:
            atributos_formatados.append(round(v, 2))
            
        nome_flor = nomes_classes[y_train[i]]
        print(f"  Atributos: {atributos_formatados} | Classe: {nome_flor}")

    print("-"*80)
    print("--- Primeiras 5 linhas do Treino (Normalizado Min-Max [0 a 1]) ---")
    for i in range(5):
        # Cria a lista formatada de forma tradicional
        atributos_formatados = []
        for v in X_train_scaled[i]:
            atributos_formatados.append(round(v, 4))
            
        nome_flor = nomes_classes[y_train[i]]
        print(f"  Atributos: {atributos_formatados} | Classe: {nome_flor}")

    print("="*80)

    valores = [1, 3, 5, 7]
    for item in valores:
        print("\n" + "="*80)
        print(f"                            AVALIAÇÃO PARA K = {item}")
        print("="*80)
        
        res_b = executar_experimento_hard(item, X_train, X_test, y_train, y_test)
        print(f"\n[HARDCORE - DADOS BRUTOS]")
        print(f"Acurácia: {res_b['Acuracia_perc']:.2f}% | Precisão: {res_b['Precisao_perc']:.2f}% | Recall: {res_b['Recall_perc']:.2f}% | Tempo: {res_b['Tempo_s']:.5f}s | Memória: {res_b['Memoria_KB']:.2f} KB")
        print("Matriz de Confusão:")
        print(res_b['Matriz'])
        print("\nDesempenho Detalhado por Flor:")
        print(classification_report(y_test, res_b['y_pred'], target_names=nomes_classes))
        
        print("-"*80)
        res_n = executar_experimento_hard(item, X_train_scaled, X_test_scaled, y_train, y_test)
        print(f"\n[HARDCORE - NORMALIZADO MIN-MAX]")
        print(f"Acurácia: {res_n['Acuracia_perc']:.2f}% | Precisão: {res_n['Precisao_perc']:.2f}% | Recall: {res_n['Recall_perc']:.2f}% | Tempo: {res_n['Tempo_s']:.5f}s | Memória: {res_n['Memoria_KB']:.2f} KB")
        print("Matriz de Confusão:")
        print(res_n['Matriz'])
        print("\nDesempenho Detalhado por Flor:")
        print(classification_report(y_test, res_n['y_pred'], target_names=nomes_classes))
        print("="*80)


