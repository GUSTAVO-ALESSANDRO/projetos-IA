import json
import random
import time

# Define os limites do domínio de busca, resolução binária e parâmetros padrão do AG
X_MIN = -10.0
X_MAX = 20.0
X_OTIMO = 1.5
FX_OTIMO = 1.75
NUM_BITS = 12
MAX_INT = (1 << NUM_BITS) - 1
TAM_POPULACAO = 11
MIN_IGUAIS_PARADA = 7
CHANCE_CRUZAMENTO = 0.60
CHANCE_INVERSAO_CORTE = 0.50
TAXA_MUTACAO = 0.01
NUM_CORTES = 3
MAX_GERACOES = 250
ARQUIVO_JSON = "historico_geracoes.json"


# Gera um cromossomo binário sorteando cada bit uniformemente entre 0 e 1
def criar_individuo(num_bits=NUM_BITS):
    individuo = []

    # Sorteia cada bit independentemente com igual chance para 0 e 1
    for _ in range(num_bits):
        individuo.append(random.randint(0, 1))

    return individuo


# Converte a lista de bits em uma string compacta em uma única linha
def formatar_cromossomo(cromossomo):
    return "".join(str(b) for b in cromossomo)


# Converte o vetor binário em inteiro e mapeia linearmente para [x_min, x_max]
def decodificar_individuo(cromossomo, x_min=X_MIN, x_max=X_MAX):
    # Calcula o valor inteiro máximo representado pela quantidade de bits
    max_int = (1 << len(cromossomo)) - 1
    k = 0

    # Acumula os bits do mais significativo para o menos significativo
    for bit in cromossomo:
        k = (k << 1) | bit

    # Garante que o valor decodificado fique sempre dentro do intervalo [x_min, x_max]
    return x_min + (k / max_int) * (x_max - x_min)


# Calcula a função quadrática de referência f(x) = x^2 - 3x + 4
def funcao_objetivo(x):
    return (x ** 2) - (3.0 * x) + 4.0


# Converte f(x) em aptidão crescente para priorizar valores menores de f(x)
def calcular_fitness(fx):
    return 1.0 / (1.0 + fx)


# Avalia um cromossomo individual e calcula seus erros em relação ao gabarito analítico
def avaliar_individuo(cromossomo, geracao, indice, x_min=X_MIN, x_max=X_MAX):
    x = decodificar_individuo(cromossomo, x_min=x_min, x_max=x_max)
    fx = funcao_objetivo(x)
    fitness = calcular_fitness(fx)
    erro_x = abs(x - X_OTIMO)
    erro_fx = abs(fx - FX_OTIMO)

    return {
        "geracao": geracao,
        "indice": indice,
        "cromossomo_lista": cromossomo,
        "cromossomo": formatar_cromossomo(cromossomo),
        "x": x,
        "fx": fx,
        "fitness": fitness,
        "erro_x": erro_x,
        "erro_fx": erro_fx,
    }


# Calcula o resumo estatístico e a evolução do erro em uma geração específica
def resumir_geracao(populacao_avaliada, melhor_acumulado_atual):
    melhor_ger = populacao_avaliada[0]
    soma_x = 0.0
    soma_fx = 0.0
    soma_fitness = 0.0
    soma_erro_x = 0.0
    soma_erro_fx = 0.0

    # Percorre a geração para calcular médias e identificar o melhor indivíduo da rodada
    for ind in populacao_avaliada:
        soma_x += ind["x"]
        soma_fx += ind["fx"]
        soma_fitness += ind["fitness"]
        soma_erro_x += ind["erro_x"]
        soma_erro_fx += ind["erro_fx"]

        # Em minimização, vence quem apresenta menor valor de f(x)
        if ind["fx"] < melhor_ger["fx"]:
            melhor_ger = ind

    # Atualiza o melhor indivíduo encontrado desde a geração 0 até a geração atual
    if melhor_ger["fx"] < melhor_acumulado_atual["valor"]:
        novo_melhor_acumulado = {
            "geracao": melhor_ger["geracao"],
            "cromossomo": melhor_ger["cromossomo"],
            "x": melhor_ger["x"],
            "valor": melhor_ger["fx"],
            "fitness": melhor_ger["fitness"],
            "erro_x": melhor_ger["erro_x"],
            "erro_fx": melhor_ger["erro_fx"],
        }
    else:
        novo_melhor_acumulado = melhor_acumulado_atual.copy()

    qtd = len(populacao_avaliada)

    return novo_melhor_acumulado, {
        "geracao": melhor_ger["geracao"],
        "melhor_da_geracao": {
            "indice": melhor_ger["indice"],
            "cromossomo": melhor_ger["cromossomo"],
            "x": melhor_ger["x"],
            "fx": melhor_ger["fx"],
            "fitness": melhor_ger["fitness"],
            "erro_x": melhor_ger["erro_x"],
            "erro_fx": melhor_ger["erro_fx"],
        },
        "melhor_acumulado": novo_melhor_acumulado,
        "medias": {
            "x": soma_x / qtd,
            "fx": soma_fx / qtd,
            "fitness": soma_fitness / qtd,
            "erro_x": soma_erro_x / qtd,
            "erro_fx": soma_erro_fx / qtd,
        },
    }


# Calcula as probabilidades da roleta proporcionalmente ao fitness de cada indivíduo
def calcular_probabilidades(populacao_avaliada):
    soma_fitness = 0.0

    for ind in populacao_avaliada:
        soma_fitness += ind["fitness"]

    probabilidades = []

    # Normaliza cada fitness pela soma total para formar uma distribuição de 0 a 1
    for ind in populacao_avaliada:
        probabilidades.append(ind["fitness"] / soma_fitness)

    return probabilidades


# Sorteia um índice da população utilizando a roleta cumulativa
def sortear_indice_por_probabilidade(probabilidades):
    sorteio = random.random()
    acumulado = 0.0

    for idx, prob in enumerate(probabilidades):
        acumulado += prob
        if sorteio <= acumulado:
            return idx

    return len(probabilidades) - 1


# Seleciona dois pais distintos de forma probabilística para formar um casal
def sortear_casal(populacao_avaliada):
    probabilidades = calcular_probabilidades(populacao_avaliada)
    idx_pai = sortear_indice_por_probabilidade(probabilidades)
    idx_mae = sortear_indice_por_probabilidade(probabilidades)

    # Garante que o mesmo indivíduo não seja sorteado como pai e mãe no mesmo casal
    while idx_mae == idx_pai:
        idx_mae = sortear_indice_por_probabilidade(probabilidades)

    return populacao_avaliada[idx_pai]["cromossomo_lista"], populacao_avaliada[idx_mae]["cromossomo_lista"]


# Realiza o cruzamento com chance de cruzamento, cortes e 50% de chance de inverter em cada corte
def cruzamento(
    pai,
    mae,
    chance_cruzamento=CHANCE_CRUZAMENTO,
    num_cortes=NUM_CORTES,
    chance_inversao_corte=CHANCE_INVERSAO_CORTE,
):
    # Quando não ocorre cruzamento, retorna cópias diretas dos cromossomos dos pais
    if random.random() > chance_cruzamento:
        return pai.copy(), mae.copy()

    tamanho = len(pai)
    # Limita a quantidade de cortes ao número de posições internas disponíveis
    cortes_validos = min(num_cortes, max(1, tamanho - 1))
    cortes = sorted(random.sample(range(1, tamanho), cortes_validos))
    limites = [0] + cortes + [tamanho]

    filho1 = []
    filho2 = []
    trocar = False

    # Percorre cada segmento delimitado pelos cortes e aplica chance de inversão
    for i in range(len(limites) - 1):
        if i > 0 and random.random() < chance_inversao_corte:
            trocar = not trocar

        inicio = limites[i]
        fim = limites[i + 1]

        if not trocar:
            filho1.extend(pai[inicio:fim])
            filho2.extend(mae[inicio:fim])
        else:
            filho1.extend(mae[inicio:fim])
            filho2.extend(pai[inicio:fim])

    return filho1, filho2


# Aplica mutação bit a bit invertendo (0 <-> 1) cada bit com probabilidade taxa_mutacao
def mutacao(cromossomo, taxa_mutacao=TAXA_MUTACAO):
    mutado = []

    for bit in cromossomo:
        if random.random() < taxa_mutacao:
            # Inverte o bit sorteado (0 vira 1 e 1 vira 0)
            mutado.append(1 - bit)
        else:
            mutado.append(bit)

    return mutado


# Gera a próxima população com filhos via cruzamento/mutação e elitismo do melhor anterior
def criar_nova_geracao(
    populacao_avaliada,
    melhor_geracao_anterior,
    chance_cruzamento=CHANCE_CRUZAMENTO,
    chance_inversao_corte=CHANCE_INVERSAO_CORTE,
    taxa_mutacao=TAXA_MUTACAO,
    num_cortes=NUM_CORTES,
):
    nova_populacao = []
    num_casais = (len(populacao_avaliada) - 1) // 2

    # Gera pares de filhos a partir de casais selecionados por roleta
    for _ in range(num_casais):
        pai, mae = sortear_casal(populacao_avaliada)
        filho1, filho2 = cruzamento(
            pai,
            mae,
            chance_cruzamento=chance_cruzamento,
            num_cortes=num_cortes,
            chance_inversao_corte=chance_inversao_corte,
        )
        nova_populacao.append(mutacao(filho1, taxa_mutacao=taxa_mutacao))
        nova_populacao.append(mutacao(filho2, taxa_mutacao=taxa_mutacao))

    # Preserva o melhor indivíduo da geração anterior via elitismo
    nova_populacao.append(melhor_geracao_anterior["cromossomo_lista"].copy())

    # Completa exatamente o tamanho da população caso o número seja par
    while len(nova_populacao) < len(populacao_avaliada):
        nova_populacao.append(criar_individuo(len(melhor_geracao_anterior["cromossomo_lista"])))

    return nova_populacao


# Verifica se pelo menos min_iguais indivíduos compartilham o mesmo valor de x
def verificar_convergencia_individuos(populacao_avaliada, min_iguais=MIN_IGUAIS_PARADA):
    for i in range(len(populacao_avaliada)):
        x_ref = populacao_avaliada[i]["x"]
        iguais = 0

        for outro in populacao_avaliada:
            if abs(outro["x"] - x_ref) < 1e-6:
                iguais += 1

        if iguais >= min_iguais:
            return True

    return False


# Remove a lista interna de bits para manter apenas o cromossomo em string no JSON
def preparar_registros_json(populacao_avaliada):
    registros_limpos = []

    for ind in populacao_avaliada:
        registros_limpos.append({
            "geracao": ind["geracao"],
            "indice": ind["indice"],
            "cromossomo": ind["cromossomo"],
            "x": ind["x"],
            "fx": ind["fx"],
            "fitness": ind["fitness"],
            "erro_x": ind["erro_x"],
            "erro_fx": ind["erro_fx"],
        })

    return registros_limpos


# Salva todas as gerações, evolução de erro e melhor indivíduo em arquivo JSON
def salvar_historico_json(resultado_ag, caminho_arquivo=ARQUIVO_JSON):
    dados_por_geracao = {}
    evolucao_por_geracao = []

    # Organiza os indivíduos e os resumos de erro/melhor por geração
    for geracao_idx, individuos in enumerate(resultado_ag["historico_populacoes"]):
        chave_geracao = f"geracao_{geracao_idx}"
        dados_por_geracao[chave_geracao] = preparar_registros_json(individuos)
        evolucao_por_geracao.append(resultado_ag["resumos_geracao"][geracao_idx])

    melhor_inicial = resultado_ag["melhor_inicial"]
    melhor_final = resultado_ag["melhor_individuo"]

    payload = {
        "parametros": resultado_ag["parametros"],
        "resumo": {
            "total_geracoes_executadas": resultado_ag["total_geracoes"],
            "tempo_execucao_segundos": round(resultado_ag["tempo_execucao"], 6),
            "melhor_inicial": melhor_inicial,
            "melhor_individuo": melhor_final,
            "erro_final_x": melhor_final["erro_x"],
            "erro_final_fx": melhor_final["erro_fx"],
        },
        "evolucao_por_geracao": evolucao_por_geracao,
        "geracoes": dados_por_geracao,
    }

    with open(caminho_arquivo, "w", encoding="utf-8") as arquivo:
        json.dump(payload, arquivo, indent=2, ensure_ascii=False)


# Executa uma rodada completa do AG e retorna todas as métricas e históricos
def executar_ag(
    tam_populacao=TAM_POPULACAO,
    num_bits=NUM_BITS,
    min_iguais_parada=None,
    chance_cruzamento=CHANCE_CRUZAMENTO,
    chance_inversao_corte=CHANCE_INVERSAO_CORTE,
    taxa_mutacao=TAXA_MUTACAO,
    num_cortes=NUM_CORTES,
    max_geracoes=MAX_GERACOES,
    seed=None,
    salvar_json=False,
    arquivo_json=ARQUIVO_JSON,
    limites_iguais=None,
):
    if seed is not None:
        random.seed(seed)

    # Resolve o limite de parada dinamicamente: usa min_iguais_parada se passado, depois limites_iguais[tam_populacao], senão o padrão
    if min_iguais_parada is not None:
        limite_iguais = min_iguais_parada
    elif limites_iguais is not None and tam_populacao in limites_iguais:
        limite_iguais = limites_iguais[tam_populacao]
    else:
        limite_iguais = MIN_IGUAIS_PARADA

    inicio_execucao = time.perf_counter()
    geracao_atual = 0
    historico_populacoes = []
    resumos_geracao = []
    populacao_atual = []

    # Gera e avalia a população inicial (geração 0)
    for indice in range(tam_populacao):
        cromossomo_lista = criar_individuo(num_bits=num_bits)
        registro = avaliar_individuo(cromossomo_lista, geracao_atual, indice)
        populacao_atual.append(registro)

    historico_populacoes.append(populacao_atual)
    melhor_registro_0 = min(populacao_atual, key=lambda item: item["fx"])

    melhor_inicial = {
        "geracao": melhor_registro_0["geracao"],
        "cromossomo": melhor_registro_0["cromossomo"],
        "x": melhor_registro_0["x"],
        "valor": melhor_registro_0["fx"],
        "fitness": melhor_registro_0["fitness"],
        "erro_x": melhor_registro_0["erro_x"],
        "erro_fx": melhor_registro_0["erro_fx"],
    }
    melhor_individuo = melhor_inicial.copy()

    _, resumo_0 = resumir_geracao(populacao_atual, melhor_individuo)
    resumos_geracao.append(resumo_0)

    # Evolui as gerações até atingir max_geracoes ou o critério de convergência
    while geracao_atual < max_geracoes:
        if verificar_convergencia_individuos(populacao_atual, min_iguais=limite_iguais):
            break

        melhor_da_geracao = min(populacao_atual, key=lambda item: item["fx"])
        cromossomos_proxima = criar_nova_geracao(
            populacao_atual,
            melhor_da_geracao,
            chance_cruzamento=chance_cruzamento,
            chance_inversao_corte=chance_inversao_corte,
            taxa_mutacao=taxa_mutacao,
            num_cortes=num_cortes,
        )
        geracao_atual += 1
        proxima_populacao_avaliada = []

        for indice, cromossomo_lista in enumerate(cromossomos_proxima):
            registro = avaliar_individuo(cromossomo_lista, geracao_atual, indice)
            proxima_populacao_avaliada.append(registro)

        populacao_atual = proxima_populacao_avaliada
        historico_populacoes.append(populacao_atual)

        # Atualiza o melhor indivíduo global caso um valor menor de f(x) seja encontrado
        for ind in populacao_atual:
            if ind["fx"] < melhor_individuo["valor"]:
                melhor_individuo = {
                    "geracao": ind["geracao"],
                    "cromossomo": ind["cromossomo"],
                    "x": ind["x"],
                    "valor": ind["fx"],
                    "fitness": ind["fitness"],
                    "erro_x": ind["erro_x"],
                    "erro_fx": ind["erro_fx"],
                }

        melhor_individuo, resumo_ger = resumir_geracao(populacao_atual, melhor_individuo)
        resumos_geracao.append(resumo_ger)

    tempo_execucao = time.perf_counter() - inicio_execucao
    total_geracoes = len(historico_populacoes) - 1

    resultado = {
        "parametros": {
            "tam_populacao": tam_populacao,
            "num_bits": num_bits,
            "min_iguais_parada": limite_iguais,
            "chance_cruzamento": chance_cruzamento,
            "chance_inversao_corte": chance_inversao_corte,
            "taxa_mutacao": taxa_mutacao,
            "num_cortes": num_cortes,
            "max_geracoes": max_geracoes,
        },
        "total_geracoes": total_geracoes,
        "tempo_execucao": tempo_execucao,
        "melhor_inicial": melhor_inicial,
        "melhor_individuo": melhor_individuo,
        "historico_populacoes": historico_populacoes,
        "resumos_geracao": resumos_geracao,
    }

    if salvar_json:
        salvar_historico_json(resultado, caminho_arquivo=arquivo_json)

    return resultado


# Executa o AG de forma independente e imprime o resumo das métricas principais
def main():
    resultado = executar_ag(seed=18, salvar_json=True, arquivo_json=ARQUIVO_JSON)
    melhor = resultado["melhor_individuo"]

    print("=== RESUMO DA EXECUÇÃO DO AG ===")
    print(f"Geração final atingida : {resultado['total_geracoes']}")
    print(f"Tempo de execução      : {resultado['tempo_execucao']:.6f} s")
    print(f"Melhor geração         : {melhor['geracao']}")
    print(f"Bits do melhor         : {melhor['cromossomo']}")
    print(f"Valor de x             : {melhor['x']:.6f} (erro vs 1.5: {melhor['erro_x']:.6f})")
    print(f"Valor de f(x)          : {melhor['valor']:.6f} (erro vs 1.75: {melhor['erro_fx']:.6f})")
    print(f"Fitness do melhor      : {melhor['fitness']:.6f}")
    print(f"Histórico salvo em     : {ARQUIVO_JSON}")


if __name__ == "__main__":
    main()