import csv
import math
import os
import matplotlib.pyplot as plt
import numpy as np
import ag

PASTA_SAIDA = "resultados_ag"

# Sementes usadas em todos os experimentos: a execução base usa a primeira (18)
# e cada cenário da análise de sensibilidade é repetido com as 10 sementes
SEED_BASE = 18
SEEDS_CENARIOS = list(range(18, 28))

# Erro em x do ponto mais próximo de 1,5 que 12 bits conseguem representar (x = 1,5018)
ERRO_MINIMO_12_BITS = 0.0019


# Garante que a pasta de saída exista antes de salvar gráficos e tabelas
def preparar_pasta_saida(pasta=PASTA_SAIDA):
    os.makedirs(pasta, exist_ok=True)


# Executa o AG N vezes com os mesmos parâmetros e calcula médias de tempo, gerações e erros
def rodar_multiplas_execucoes(
    num_execucoes=10,
    tam_populacao=ag.TAM_POPULACAO,
    chance_cruzamento=ag.CHANCE_CRUZAMENTO,
    taxa_mutacao=ag.TAXA_MUTACAO,
    max_geracoes=ag.MAX_GERACOES,
    min_iguais_parada=ag.MIN_IGUAIS_PARADA,
):
    execucoes = []
    soma_tempo = 0.0
    soma_geracoes = 0.0
    soma_erro_x = 0.0
    soma_erro_fx = 0.0

    # Repete o experimento com sementes determinísticas distintas para avaliar médias
    for rodada in range(num_execucoes):
        res = ag.executar_ag(
            tam_populacao=tam_populacao,
            chance_cruzamento=chance_cruzamento,
            taxa_mutacao=taxa_mutacao,
            max_geracoes=max_geracoes,
            min_iguais_parada=min_iguais_parada,
            seed=18 + rodada,
            salvar_json=False,
        )
        melhor = res["melhor_individuo"]
        execucoes.append({
            "rodada": rodada + 1,
            "geracoes": res["total_geracoes"],
            "tempo": res["tempo_execucao"],
            "melhor_inicial_x": res["melhor_inicial"]["x"],
            "melhor_inicial_fx": res["melhor_inicial"]["valor"],
            "melhor_final_x": melhor["x"],
            "melhor_final_fx": melhor["valor"],
            "melhor_cromossomo": melhor["cromossomo"],
            "erro_x": melhor["erro_x"],
            "erro_fx": melhor["erro_fx"],
        })
        soma_tempo += res["tempo_execucao"]
        soma_geracoes += res["total_geracoes"]
        soma_erro_x += melhor["erro_x"]
        soma_erro_fx += melhor["erro_fx"]

    metricas_medias = {
        "num_execucoes": num_execucoes,
        "tempo_medio": soma_tempo / num_execucoes,
        "geracao_media": soma_geracoes / num_execucoes,
        "erro_x_medio": soma_erro_x / num_execucoes,
        "erro_fx_medio": soma_erro_fx / num_execucoes,
        "melhor_erro_fx": min(item["erro_fx"] for item in execucoes),
        "pior_erro_fx": max(item["erro_fx"] for item in execucoes),
    }

    return execucoes, metricas_medias


# Gera gráficos das métricas agregadas ao longo das 10 execuções
def plotar_metricas_10_execucoes(execucoes, metricas_medias, pasta=PASTA_SAIDA):
    rodadas = [item["rodada"] for item in execucoes]
    geracoes = [item["geracoes"] for item in execucoes]
    erros_fx = [item["erro_fx"] for item in execucoes]
    erros_x = [item["erro_x"] for item in execucoes]
    tempos_ms = [item["tempo"] * 1000.0 for item in execucoes]

    fig, eixos = plt.subplots(2, 2, figsize=(12, 8))

    # Gerações atingidas por rodada e média geral
    eixos[0, 0].bar(rodadas, geracoes, color="#4C72B0")
    eixos[0, 0].axhline(
        metricas_medias["geracao_media"],
        color="#C44E52",
        linestyle="--",
        label=f"Média: {metricas_medias['geracao_media']:.1f}",
    )
    eixos[0, 0].set_title("Gerações por Execução")
    eixos[0, 0].set_xlabel("Execução")
    eixos[0, 0].set_ylabel("Gerações")
    eixos[0, 0].legend()

    # Erro absoluto em f(x) em relação ao gabarito 1.75
    eixos[0, 1].plot(rodadas, erros_fx, marker="o", color="#2A9D8F")
    eixos[0, 1].axhline(
        metricas_medias["erro_fx_medio"],
        color="#E76F51",
        linestyle="--",
        label=f"Média: {metricas_medias['erro_fx_medio']:.5f}",
    )
    eixos[0, 1].set_title("Erro |f(x) - 1.75| por Execução")
    eixos[0, 1].set_xlabel("Execução")
    eixos[0, 1].set_ylabel("Erro em f(x)")
    eixos[0, 1].legend()

    # Erro absoluto em x em relação ao gabarito 1.5
    eixos[1, 0].plot(rodadas, erros_x, marker="s", color="#264653")
    eixos[1, 0].axhline(
        metricas_medias["erro_x_medio"],
        color="#E9C46A",
        linestyle="--",
        label=f"Média: {metricas_medias['erro_x_medio']:.5f}",
    )
    eixos[1, 0].set_title("Erro |x - 1.5| por Execução")
    eixos[1, 0].set_xlabel("Execução")
    eixos[1, 0].set_ylabel("Erro em x")
    eixos[1, 0].legend()

    # Tempo de execução em milissegundos
    tempo_medio_ms = metricas_medias["tempo_medio"] * 1000.0
    eixos[1, 1].bar(rodadas, tempos_ms, color="#6D597A")
    eixos[1, 1].axhline(
        tempo_medio_ms,
        color="#E56B6F",
        linestyle="--",
        label=f"Média: {tempo_medio_ms:.3f} ms",
    )
    eixos[1, 1].set_title("Tempo de Execução por Rodada")
    eixos[1, 1].set_xlabel("Execução")
    eixos[1, 1].set_ylabel("Tempo (ms)")
    eixos[1, 1].legend()

    plt.tight_layout()
    caminho = os.path.join(pasta, "metricas_10_execucoes.png")
    plt.savefig(caminho, dpi=150)
    plt.close(fig)


# Gera gráfico da evolução do erro e do melhor indivíduo ao longo das gerações até a última
def plotar_evolucao_erro_e_melhor(resultado_ag, pasta=PASTA_SAIDA):
    resumos = resultado_ag["resumos_geracao"]
    geracoes = [r["geracao"] for r in resumos]
    erro_melhor_acumulado_fx = [r["melhor_acumulado"]["erro_fx"] for r in resumos]
    erro_medio_fx = [r["medias"]["erro_fx"] for r in resumos]
    melhor_acumulado_x = [r["melhor_acumulado"]["x"] for r in resumos]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Evolução do erro acumulado do melhor indivíduo e erro médio da geração
    ax1.plot(geracoes, erro_melhor_acumulado_fx, marker="o", label="Erro |f(x) - 1.75| (Melhor Acumulado)")
    ax1.plot(geracoes, erro_medio_fx, linestyle="--", marker="x", label="Erro Médio |f(x) - 1.75| da Geração")
    ax1.set_title("Evolução do Erro em Função das Gerações")
    ax1.set_ylabel("Erro Absoluto em f(x)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Evolução do valor x do melhor indivíduo acumulado até a última geração
    ax2.plot(geracoes, melhor_acumulado_x, marker="d", color="#1D3557", label="x do Melhor Indivíduo Acumulado")
    ax2.axhline(ag.X_OTIMO, color="#2A9D8F", linestyle="--", label="Mínimo Analítico (x = 1.5)")
    ax2.set_title("Evolução do Melhor Indivíduo (x) até a Última Geração")
    ax2.set_xlabel("Geração")
    ax2.set_ylabel("Valor de x")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    caminho = os.path.join(pasta, "evolucao_erro_e_melhor.png")
    plt.savefig(caminho, dpi=150)
    plt.close(fig)


# Plota a melhor aptidão e a aptidão média da população em cada geração
def plotar_evolucao_aptidao(resultado_ag, pasta=PASTA_SAIDA):
    resumos = resultado_ag["resumos_geracao"]
    geracoes = [r["geracao"] for r in resumos]
    melhor_fitness = [r["melhor_da_geracao"]["fitness"] for r in resumos]
    media_fitness = [r["medias"]["fitness"] for r in resumos]
    fitness_otimo = ag.calcular_fitness(ag.FX_OTIMO)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(geracoes, melhor_fitness, marker="o", color="#1D3557", label="Melhor aptidão da geração")
    ax.plot(geracoes, media_fitness, marker="x", linestyle="--", color="#E76F51", label="Aptidão média da população")

    # Linha de referência: aptidão do mínimo analítico, 1 / (1 + 1,75)
    ax.axhline(fitness_otimo, color="#2A9D8F", linestyle=":", label=f"Aptidão ótima = {fitness_otimo:.4f}")
    ax.set_title("Evolução da Aptidão ao Longo das Gerações")
    ax.set_xlabel("Geração")
    ax.set_ylabel("Fitness = 1 / (1 + f(x))")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    caminho = os.path.join(pasta, "evolucao_aptidao.png")
    plt.savefig(caminho, dpi=150)
    plt.close(fig)


# Analisa uma geração específica (ex.: "primeira", "ultima" ou um índice inteiro externo)
def plotar_geracao_especifica(resultado_ag, geracao_alvo="ultima", pasta=PASTA_SAIDA):
    historico = resultado_ag["historico_populacoes"]
    ultimo_indice = len(historico) - 1

    # Resolve qual geração será inspecionada com base no parâmetro informado
    if geracao_alvo == "primeira":
        idx_ger = 0
    elif geracao_alvo == "ultima":
        idx_ger = ultimo_indice
    else:
        idx_ger = max(0, min(int(geracao_alvo), ultimo_indice))

    individuos = historico[idx_ger]
    indices = [ind["indice"] for ind in individuos]
    erros_fx = [ind["erro_fx"] for ind in individuos]
    erros_x = [ind["erro_x"] for ind in individuos]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.bar(indices, erros_fx, color="#457B9D")
    ax1.set_title(f"Geração {idx_ger} - Erro |f(x) - 1.75| por Indivíduo")
    ax1.set_xlabel("Índice do Indivíduo")
    ax1.set_ylabel("Erro em f(x)")

    ax2.bar(indices, erros_x, color="#E76F51")
    ax2.set_title(f"Geração {idx_ger} - Erro |x - 1.5| por Indivíduo")
    ax2.set_xlabel("Índice do Indivíduo")
    ax2.set_ylabel("Erro em x")

    plt.tight_layout()
    nome_arquivo = f"analise_geracao_{idx_ger}.png"
    caminho = os.path.join(pasta, nome_arquivo)
    plt.savefig(caminho, dpi=150)
    plt.close(fig)


# Plota f(x) em linha verde, pontos iniciais em azul, finais em vermelho e melhor em preto
def plotar_funcao_e_populacoes(resultado_ag, pasta=PASTA_SAIDA):
    historico = resultado_ag["historico_populacoes"]
    pop_inicial = historico[0]
    pop_final = historico[-1]
    melhor = resultado_ag["melhor_individuo"]

    malha_x = np.linspace(ag.X_MIN, ag.X_MAX, 400)
    malha_y = (malha_x ** 2) - (3.0 * malha_x) + 4.0

    x_inicial = [ind["x"] for ind in pop_inicial]
    y_inicial = [ind["fx"] for ind in pop_inicial]

    x_final = [ind["x"] for ind in pop_final]
    y_final = [ind["fx"] for ind in pop_final]

    fig, ax = plt.subplots(figsize=(10, 6))

    # Curva matemática da função objetivo desenhada em linha verde
    ax.plot(malha_x, malha_y, color="green", linewidth=2.0, label="f(x) = x² - 3x + 4")

    # Pontos da geração inicial em azul e da geração final em vermelho
    ax.scatter(x_inicial, y_inicial, color="blue", s=55, zorder=3, label="Geração Inicial (Azul)")
    ax.scatter(x_final, y_final, color="red", s=55, zorder=4, label="Geração Final (Vermelho)")

    # Melhor indivíduo destacado em preto
    ax.scatter(
        [melhor["x"]],
        [melhor["valor"]],
        color="black",
        s=95,
        marker="D",
        zorder=5,
        label=f"Melhor Indivíduo (Preto): x={melhor['x']:.3f}, f(x)={melhor['valor']:.3f}",
    )

    ax.set_title("Comparação: Função Objetivo, População Inicial, Final e Melhor Indivíduo")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    caminho = os.path.join(pasta, "funcao_comparacao_geracoes.png")
    plt.savefig(caminho, dpi=150)
    plt.close(fig)


# Renderiza uma tabela de dados como imagem PNG para uso direto no relatório ou apresentação
def salvar_imagem_tabela(titulo, linhas, colunas, nome_imagem, pasta=PASTA_SAIDA):
    linhas_texto = []

    # Formata cada célula para exibição legível dentro da tabela visual
    for linha in linhas:
        celulas = []
        for col in colunas:
            val = linha[col]
            if isinstance(val, float):
                celulas.append(f"{val:.4f}")
            else:
                celulas.append(str(val))
        linhas_texto.append(celulas)

    largura = max(14, len(colunas) * 2.1)
    altura = max(3.5, (len(linhas_texto) + 2) * 0.55)
    fig, ax = plt.subplots(figsize=(largura, altura))
    ax.axis("off")
    ax.set_title(titulo, fontsize=12, fontweight="bold", pad=12)

    tabela = ax.table(
        cellText=linhas_texto,
        colLabels=colunas,
        loc="center",
        cellLoc="center",
    )
    tabela.auto_set_font_size(False)
    tabela.set_fontsize(9)
    tabela.scale(1.0, 1.45)

    # Destaca o cabeçalho da tabela para facilitar a leitura visual
    for (row, col), cell in tabela.get_celld().items():
        if row == 0:
            cell.set_facecolor("#264653")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#F4F6F8")

    plt.tight_layout()
    caminho_png = os.path.join(pasta, nome_imagem)
    plt.savefig(caminho_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


# Gera gráficos comparativos de gerações e erro a partir das linhas de uma tabela de cenários
def plotar_graficos_cenarios(titulo_base, linhas, rotulos, nome_imagem, pasta=PASTA_SAIDA):
    geracoes = [item["geracoes_media"] for item in linhas]
    erros_x = [item["erro_x_medio"] for item in linhas]
    posicoes = np.arange(len(rotulos))
    n = len(SEEDS_CENARIOS)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)

    # Compara a média de gerações executadas em cada cenário
    ax1.bar(posicoes, geracoes, color="#4C72B0")
    ax1.set_title(f"{titulo_base} - Gerações (média de {n} execuções)")
    ax1.set_ylabel("Gerações")
    ax1.grid(True, axis="y", alpha=0.3)

    # Compara o erro médio em x em relação ao gabarito 1,5 em cada cenário
    ax2.bar(posicoes, erros_x, color="#2A9D8F")
    ax2.set_title(f"{titulo_base} - Erro final |x - 1,5| (média de {n} execuções)")
    ax2.set_xlabel("Cenário")
    ax2.set_ylabel("Erro em x")
    ax2.set_xticks(posicoes)
    ax2.set_xticklabels(rotulos, rotation=25, ha="right")
    ax2.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    caminho_png = os.path.join(pasta, nome_imagem)
    plt.savefig(caminho_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


# Imprime e salva uma tabela em CSV a partir de uma lista de dicionários
def exibir_e_salvar_tabela(titulo, linhas, colunas, nome_arquivo_csv, pasta=PASTA_SAIDA):
    print(f"\n=== {titulo} ===")
    print(" | ".join(colunas))
    print("-" * 110)

    for linha in linhas:
        valores_formatados = []
        for col in colunas:
            val = linha[col]
            if isinstance(val, float):
                valores_formatados.append(f"{val:.4f}")
            else:
                valores_formatados.append(str(val))
        print(" | ".join(valores_formatados))

    caminho_csv = os.path.join(pasta, nome_arquivo_csv)
    with open(caminho_csv, "w", newline="", encoding="utf-8") as arq:
        escritor = csv.DictWriter(arq, fieldnames=colunas)
        escritor.writeheader()
        escritor.writerows(linhas)


# Roda um cenário com várias sementes e devolve as médias de gerações e erros
def rodar_cenario(seeds=SEEDS_CENARIOS, **parametros_ag):
    geracoes = []
    erros_x = []
    erros_fx = []
    acertos = 0

    for seed in seeds:
        res = ag.executar_ag(seed=seed, salvar_json=False, **parametros_ag)
        melhor = res["melhor_individuo"]
        geracoes.append(res["total_geracoes"])
        erros_x.append(melhor["erro_x"])
        erros_fx.append(melhor["erro_fx"])

        # Conta como acerto quando o AG chega no ponto mais próximo de 1,5 que 12 bits representam
        if melhor["erro_x"] <= ERRO_MINIMO_12_BITS:
            acertos += 1

    return {
        "geracoes_media": float(np.mean(geracoes)),
        "erro_x_medio": float(np.mean(erros_x)),
        "erro_x_pior": float(np.max(erros_x)),
        "erro_fx_medio": float(np.mean(erros_fx)),
        "acertos": f"{acertos}/{len(seeds)}",
    }


COLUNAS_CENARIOS = [
    "mut_pct",
    "cruz_pct",
    "tam_pop",
    "min_iguais",
    "geracoes_media",
    "erro_x_medio",
    "erro_x_pior",
    "erro_fx_medio",
    "acertos",
]


# Executa cada par (mutação %, cruzamento %) com 10 sementes e gera CSV, imagem de tabela e gráfico
def experimentar_probabilidades(pares_mut_cruz, tam_populacao=ag.TAM_POPULACAO, pasta=PASTA_SAIDA):
    tabela_probabilidades = []
    rotulos = []

    for mut_pct, cruz_pct in pares_mut_cruz:
        medias = rodar_cenario(
            tam_populacao=tam_populacao,
            taxa_mutacao=mut_pct / 100.0,
            chance_cruzamento=cruz_pct / 100.0,
        )
        linha = {
            "mut_pct": mut_pct,
            "cruz_pct": cruz_pct,
            "tam_pop": tam_populacao,
            "min_iguais": ag.MIN_IGUAIS_PARADA,
        }
        linha.update(medias)
        tabela_probabilidades.append(linha)
        rotulos.append(f"M:{mut_pct}% / C:{cruz_pct}%")

    exibir_e_salvar_tabela(
        "TABELA - VARIAÇÃO DE MUTAÇÃO (%) E CRUZAMENTO (%) - MÉDIA DE 10 SEEDS",
        tabela_probabilidades,
        COLUNAS_CENARIOS,
        "tabela_probabilidades.csv",
        pasta=pasta,
    )
    salvar_imagem_tabela(
        "Tabela - Variação de Mutação (%) e Cruzamento (%) - média de 10 seeds",
        tabela_probabilidades,
        COLUNAS_CENARIOS,
        "tabela_probabilidades.png",
        pasta=pasta,
    )
    plotar_graficos_cenarios(
        "Mutação x Cruzamento",
        tabela_probabilidades,
        rotulos,
        "grafico_tabela_probabilidades.png",
        pasta=pasta,
    )
    return tabela_probabilidades


# Varia o tamanho da população mantendo pm e pc fixos. O critério de parada é ajustado
# na mesma proporção da execução base (7 de 11, cerca de 64% da população iguais),
# para que a comparação entre tamanhos não seja distorcida pelo critério de parada
def experimentar_tamanhos_populacao(tamanhos_pop, taxa_mut=0.01, chance_cruz=0.60, pasta=PASTA_SAIDA):
    tabela_populacoes = []
    rotulos = []
    proporcao = ag.MIN_IGUAIS_PARADA / ag.TAM_POPULACAO

    for tam in tamanhos_pop:
        min_iguais = math.ceil(proporcao * tam)
        medias = rodar_cenario(
            tam_populacao=tam,
            taxa_mutacao=taxa_mut,
            chance_cruzamento=chance_cruz,
            min_iguais_parada=min_iguais,
        )
        linha = {
            "mut_pct": int(taxa_mut * 100),
            "cruz_pct": int(chance_cruz * 100),
            "tam_pop": tam,
            "min_iguais": min_iguais,
        }
        linha.update(medias)
        tabela_populacoes.append(linha)
        rotulos.append(f"Pop={tam}")

    exibir_e_salvar_tabela(
        "TABELA - VARIAÇÃO DO TAMANHO DA POPULAÇÃO (MUT 1% / CRUZ 60%) - MÉDIA DE 10 SEEDS",
        tabela_populacoes,
        COLUNAS_CENARIOS,
        "tabela_tamanhos_populacao.csv",
        pasta=pasta,
    )
    salvar_imagem_tabela(
        "Tabela - Variação do Tamanho da População (Mut 1% / Cruz 60%) - média de 10 seeds",
        tabela_populacoes,
        COLUNAS_CENARIOS,
        "tabela_tamanhos_populacao.png",
        pasta=pasta,
    )
    plotar_graficos_cenarios(
        "Tamanho da População",
        tabela_populacoes,
        rotulos,
        "grafico_tabela_tamanhos_populacao.png",
        pasta=pasta,
    )
    return tabela_populacoes


# Coordena as 10 execuções, gráficos e tabelas experimentais
def main():
    preparar_pasta_saida(PASTA_SAIDA)

    # Executa 10 vezes (seeds 18 a 27) e gera gráficos de tempo, gerações e erros
    execucoes_10, medias_10 = rodar_multiplas_execucoes(num_execucoes=10)
    print("=== MÉTRICAS MÉDIAS EM 10 EXECUÇÕES ===")
    print(f"Tempo médio   : {medias_10['tempo_medio']:.6f} s")
    print(f"Geração média : {medias_10['geracao_media']:.2f}")
    print(f"Erro médio x  : {medias_10['erro_x_medio']:.6f}")
    print(f"Erro médio f(x): {medias_10['erro_fx_medio']:.6f}")
    for item in execucoes_10:
        print(f"  execução {item['rodada']:2d}: {item['geracoes']:3d} gerações, x = {item['melhor_final_x']:.4f}, erro x = {item['erro_x']:.4f}")
    plotar_metricas_10_execucoes(execucoes_10, medias_10, pasta=PASTA_SAIDA)

    # Execução base com a mesma seed do ag.py (18), usada nos gráficos de evolução
    resultado_base = ag.executar_ag(seed=SEED_BASE, salvar_json=True, arquivo_json=ag.ARQUIVO_JSON)
    plotar_evolucao_aptidao(resultado_base, pasta=PASTA_SAIDA)
    plotar_evolucao_erro_e_melhor(resultado_base, pasta=PASTA_SAIDA)
    plotar_geracao_especifica(resultado_base, geracao_alvo="primeira", pasta=PASTA_SAIDA)
    plotar_geracao_especifica(resultado_base, geracao_alvo="ultima", pasta=PASTA_SAIDA)
    plotar_geracao_especifica(resultado_base, geracao_alvo=2, pasta=PASTA_SAIDA)
    plotar_funcao_e_populacoes(resultado_base, pasta=PASTA_SAIDA)

    # Cenários de mutação x cruzamento (população 11), do mais baixo ao mais alto
    pares_mut_cruz = [
        (1, 1),
        (1, 60),
        (1, 100),
        (5, 80),
        (10, 90),
        (30, 60),
        (60, 1),
        (100, 60),
        (100, 100),
    ]
    experimentar_probabilidades(pares_mut_cruz, tam_populacao=ag.TAM_POPULACAO, pasta=PASTA_SAIDA)

    # Cenários de tamanho de população com mutação 1% e cruzamento 60%
    tamanhos_pop = [11, 20, 51, 80]
    experimentar_tamanhos_populacao(tamanhos_pop, taxa_mut=0.01, chance_cruz=0.60, pasta=PASTA_SAIDA)

    print(f"\nGráficos e tabelas salvos na pasta '{PASTA_SAIDA}/'.")


if __name__ == "__main__":
    main()
