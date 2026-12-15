# Instalações
"""
python -m pip install langgraph langchain langchain-core langchain-groq pydantic pygame
"""

# Importações
import json
import csv
import math
import os
import threading
import time
from getpass import getpass

import warnings
import pygame
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

warnings.filterwarnings("ignore")

# Constantes do jogo
VAZIO = 0
PRETA = 1
BRANCA = -1
NOME_COR = {PRETA: "PRETAS", BRANCA: "BRANCAS"}
SIMBOLO = {VAZIO: ".", PRETA: "P", BRANCA: "B"}
TAMANHO = 8
COLUNAS = "ABCDEFGH"
DIRECOES = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# Casas estratégicas usadas pela heurística
CANTOS = {(0, 0), (0, 7), (7, 0), (7, 7)}
# Casas X e C (vizinhas dos cantos) -> canto ao qual cada uma está ligada
CASAS_PERIGOSAS = {
    (1, 1): (0, 0), (0, 1): (0, 0), (1, 0): (0, 0),
    (1, 6): (0, 7), (0, 6): (0, 7), (1, 7): (0, 7),
    (6, 1): (7, 0), (7, 1): (7, 0), (6, 0): (7, 0),
    (6, 6): (7, 7), (7, 6): (7, 7), (6, 7): (7, 7),
}

# Constantes do agente
DELAY_AGENTE = 0.5  # segundos mínimos que cada agente leva para jogar
MAX_PASSOS_POR_RODADA = 4  # máximo de agentes chamados por turno, para evitar loops
AGENTES = ["observador", "estrategista", "executor"]
PREFIXO_JOGADA_OK = "Jogada executada com sucesso"
HISTORICO_NO_PROMPT = 6  # quantas jogadas recentes aparecem para a LLM
TOP_JOGADAS_NO_PROMPT = 6  # quantas jogadas do ranking a LLM recebe, para economizar tokens

# Constantes da interface
TAM_CASA = 68
TAM_TABULEIRO = TAM_CASA * TAMANHO
TABULEIRO_X = 40
TABULEIRO_Y = 110
PAINEL_X = TABULEIRO_X + TAM_TABULEIRO + 36
PAINEL_L = 330
LARGURA = PAINEL_X + PAINEL_L + 40
ALTURA = TABULEIRO_Y + TAM_TABULEIRO + 40

COR_FUNDO = (28, 30, 38)
COR_PAINEL = (42, 45, 56)
COR_TABULEIRO = (22, 120, 72)
COR_HOVER = (36, 140, 88)
COR_LINHA = (12, 70, 42)
COR_MOLDURA = (60, 40, 20)
COR_TEXTO = (235, 235, 240)
COR_TEXTO_SUAVE = (160, 165, 180)
COR_DESTAQUE = (250, 205, 80)
COR_AVISO = (255, 150, 70)
COR_BOTAO = (70, 90, 160)
COR_BOTAO_HOVER = (95, 120, 200)
COR_VALIDA = (255, 245, 150)
COR_ULTIMA = (235, 70, 70)

# Bloqueia 2 threads mexerem no tabuleiro juntas (a interface e o agente rodam em threads diferentes)
JOGO_LOCK = threading.RLock()
CSV_LOCK = threading.Lock()

TIPO_AGENTE_LLM = "LLM"
TIPO_AGENTE_MINIMAX = "Minimax"
CSV_GERAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "historico_geral.csv")
CSV_TORNEIO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "historico_torneio.csv")
CSV_CAMPOS = [
    "id", "brancas", "pretas", "qtd_movimentos_brancas", "qtd_movimentos_pretas",
    "tempo_brancas", "tempo_pretas", "vencedor", "pecas_brancas", "pecas_pretas",
    "matriz_final",
]
CSV_TORNEIO_CAMPOS = CSV_CAMPOS + ["rodada", "pontos_brancas", "pontos_pretas"]



# Variáveis de Ambiente e Configuração da LLM
if "GROQ_API_KEY" not in os.environ:
    os.environ["GROQ_API_KEY"] = getpass("Cole sua Groq API Key: ")

print("Credenciais configuradas com segurança!")

# Instância base do LLM Groq
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)




# Regras do Othello (funções puras, só mexem no tabuleiro que recebem)
def para_notacao(posicao) -> str:
    """Converte (linha, coluna) em notação de xadrez. Ex: (2, 3) -> 'D3'."""
    linha, coluna = posicao
    return f"{COLUNAS[coluna]}{linha + 1}"

def de_notacao(texto):
    """Converte 'D3' em (linha, coluna). Retorna None se o formato for inválido."""
    texto = str(texto).strip().upper()
    if len(texto) != 2 or texto[0] not in COLUNAS or texto[1] not in "12345678":
        return None
    return int(texto[1]) - 1, COLUNAS.index(texto[0])

def pecas_para_virar(tabuleiro, linha, coluna, jogador):
    """Lista as peças adversárias que seriam viradas se o jogador jogasse nessa casa."""
    if tabuleiro[linha][coluna] != VAZIO:
        return []

    viradas = []
    for d_linha, d_coluna in DIRECOES:
        caminho = []
        l, c = linha + d_linha, coluna + d_coluna

        # Anda na direção enquanto houver peças do adversário
        while 0 <= l < TAMANHO and 0 <= c < TAMANHO and tabuleiro[l][c] == -jogador:
            caminho.append((l, c))
            l += d_linha
            c += d_coluna

        # Só vale se o caminho terminar numa peça do próprio jogador (flanqueamento)
        if caminho and 0 <= l < TAMANHO and 0 <= c < TAMANHO and tabuleiro[l][c] == jogador:
            viradas.extend(caminho)
    return viradas

def listar_movimentos_validos(tabuleiro, jogador):
    """Retorna {(linha, coluna): [peças que serão viradas]} para todas as jogadas legais."""
    movimentos = {}
    for linha in range(TAMANHO):
        for coluna in range(TAMANHO):
            viradas = pecas_para_virar(tabuleiro, linha, coluna, jogador)
            if viradas:
                movimentos[(linha, coluna)] = viradas
    return movimentos

def simular_jogada(tabuleiro, linha, coluna, jogador, viradas):
    """Devolve uma CÓPIA do tabuleiro com a jogada aplicada (usado pela heurística)."""
    novo = [lin[:] for lin in tabuleiro]
    novo[linha][coluna] = jogador
    for l, c in viradas:
        novo[l][c] = jogador
    return novo

def contar_pecas(tabuleiro):
    pretas = sum(lin.count(PRETA) for lin in tabuleiro)
    brancas = sum(lin.count(BRANCA) for lin in tabuleiro)
    return pretas, brancas

# Heurística do Othello
def avaliar_jogadas(tabuleiro, jogador):
    """
    Avalia cada jogada válida e devolve a lista ordenada da melhor para a pior.
    Critérios: 1) cantos, 2) evitar jogadas perigosas, 3) maior número de peças viradas
    (desempate: deixar o adversário com menos jogadas possíveis).
    """
    avaliacoes = []
    for (linha, coluna), viradas in listar_movimentos_validos(tabuleiro, jogador).items():
        novo = simular_jogada(tabuleiro, linha, coluna, jogador, viradas)
        mobilidade_adversario = len(listar_movimentos_validos(novo, -jogador))
        canto_vizinho = CASAS_PERIGOSAS.get((linha, coluna))

        if (linha, coluna) in CANTOS:
            categoria, base = "CANTO", 1000
        # Casa ao lado de um canto AINDA vazio entrega o canto para o adversário
        elif canto_vizinho and tabuleiro[canto_vizinho[0]][canto_vizinho[1]] == VAZIO:
            categoria, base = "PERIGOSA", -500
        else:
            categoria, base = "NORMAL", 0

        avaliacoes.append({
            "jogada": para_notacao((linha, coluna)),
            "categoria": categoria,
            "viradas": len(viradas),
            "mobilidade_adversario": mobilidade_adversario,
            "pontos": base + len(viradas) * 10 - mobilidade_adversario,
        })

    avaliacoes.sort(key=lambda a: a["pontos"], reverse=True)
    return avaliacoes

def explicar_avaliacao(avaliacao) -> str:
    """Texto curto explicando a jogada, usado como explicação quando a LLM não responde."""
    jogada, viradas = avaliacao["jogada"], avaliacao["viradas"]
    if avaliacao["categoria"] == "CANTO":
        return f"{jogada} é um canto: a peça nunca mais pode ser virada. Vira {viradas} peça(s)."
    if avaliacao["categoria"] == "PERIGOSA":
        return f"Todas as opções são arriscadas, {jogada} é a menos ruim (vira {viradas} peça(s))."
    return (f"Sem cantos ou riscos relevantes: {jogada} vira {viradas} peça(s) "
            f"e deixa o adversário com {avaliacao['mobilidade_adversario']} jogada(s).")

def avaliar_tabuleiro_minimax(tabuleiro, jogador):
    """Avaliação posicional e de mobilidade para o agente Minimax."""
    pesos = [
        [100, -20, 10,  5,  5, 10, -20, 100],
        [-20, -40, -2, -2, -2, -2, -40, -20],
        [10,  -2,  5,  1,  1,  5,  -2,  10],
        [5,   -2,  1,  1,  1,  1,  -2,   5],
        [5,   -2,  1,  1,  1,  1,  -2,   5],
        [10,  -2,  5,  1,  1,  5,  -2,  10],
        [-20, -40, -2, -2, -2, -2, -40, -20],
        [100, -20, 10,  5,  5, 10, -20, 100],
    ]
    posicion = sum(
        pesos[l][c] * (1 if tabuleiro[l][c] == jogador else -1)
        for l in range(TAMANHO) for c in range(TAMANHO)
        if tabuleiro[l][c] != VAZIO
    )
    mobilidade = (
        len(listar_movimentos_validos(tabuleiro, jogador))
        - len(listar_movimentos_validos(tabuleiro, -jogador))
    )
    pretas, brancas = contar_pecas(tabuleiro)
    diferenca_pecas = (pretas - brancas) * jogador
    return posicion + 8 * mobilidade + diferenca_pecas

def buscar_minimax(tabuleiro, jogador, profundidade, maximizando, alpha, beta, perspectiva=None):
    if perspectiva is None:
        perspectiva = jogador
    movimentos = listar_movimentos_validos(tabuleiro, jogador)
    fim_de_jogo = not movimentos and not listar_movimentos_validos(tabuleiro, -jogador)
    if profundidade == 0 or fim_de_jogo:
        if fim_de_jogo:
            pretas, brancas = contar_pecas(tabuleiro)
            return (brancas - pretas) * perspectiva * 1000, None
        return avaliar_tabuleiro_minimax(tabuleiro, perspectiva), None
    if not movimentos:
        return buscar_minimax(
            tabuleiro, -jogador, profundidade - 1, not maximizando, alpha, beta, perspectiva
        )[0], None

    melhor_posicao = None
    melhor_valor = -math.inf if maximizando else math.inf
    for posicao, viradas in movimentos.items():
        novo = simular_jogada(tabuleiro, *posicao, jogador, viradas)
        valor, _ = buscar_minimax(
            novo, -jogador, profundidade - 1, not maximizando, alpha, beta, perspectiva
        )
        if (maximizando and valor > melhor_valor) or (not maximizando and valor < melhor_valor):
            melhor_valor, melhor_posicao = valor, posicao
        if maximizando:
            alpha = max(alpha, melhor_valor)
        else:
            beta = min(beta, melhor_valor)
        if beta <= alpha:
            break
    return melhor_valor, melhor_posicao

def escolher_jogada_minimax(tabuleiro, jogador, profundidade=2):
    """Retorna (notação, explicação) para a melhor jogada encontrada."""
    movimentos = listar_movimentos_validos(tabuleiro, jogador)
    if not movimentos:
        return None, "Não há jogadas válidas."
    _, posicao = buscar_minimax(tabuleiro, jogador, profundidade, True, -math.inf, math.inf)
    avaliacao = next(
        (item for item in avaliar_jogadas(tabuleiro, jogador)
         if item["jogada"] == para_notacao(posicao)),
        None,
    )
    motivo = explicar_avaliacao(avaliacao) if avaliacao else "Melhor resultado na busca Minimax."
    return para_notacao(posicao), f"[Minimax] {motivo}"

def iniciar_csv_torneio(caminho=CSV_TORNEIO):
    with CSV_LOCK, open(caminho, "w", newline="", encoding="utf-8") as arquivo:
        csv.DictWriter(arquivo, fieldnames=CSV_TORNEIO_CAMPOS).writeheader()

def proximo_id_csv(caminho):
    if not os.path.exists(caminho):
        return 1
    with open(caminho, "r", newline="", encoding="utf-8") as arquivo:
        linhas = csv.DictReader(arquivo)
        ids = [int(linha["id"]) for linha in linhas if linha.get("id", "").isdigit()]
    return max(ids, default=0) + 1

def registrar_partida(jogo, torneio=False):
    """Acrescenta uma partida concluída aos CSVs, sem duplicar seu registro."""
    with CSV_LOCK:
        pretas, brancas = contar_pecas(jogo.tabuleiro)
        if pretas > brancas:
            vencedor = "PRETAS"
        elif brancas > pretas:
            vencedor = "BRANCAS"
        else:
            vencedor = "EMPATE"
        linha = {
            "id": proximo_id_csv(CSV_GERAL),
            "brancas": jogo.nomes_jogadores.get(BRANCA, "Player"),
            "pretas": jogo.nomes_jogadores.get(PRETA, "Player"),
            "qtd_movimentos_brancas": jogo.movimentos_por_cor[BRANCA],
            "qtd_movimentos_pretas": jogo.movimentos_por_cor[PRETA],
            "tempo_brancas": f"{jogo.tempo_por_cor[BRANCA]:.3f}",
            "tempo_pretas": f"{jogo.tempo_por_cor[PRETA]:.3f}",
            "vencedor": vencedor,
            "pecas_brancas": brancas,
            "pecas_pretas": pretas,
            "matriz_final": json.dumps(jogo.tabuleiro, ensure_ascii=False),
        }
        existe = os.path.exists(CSV_GERAL) and os.path.getsize(CSV_GERAL) > 0
        with open(CSV_GERAL, "a", newline="", encoding="utf-8") as arquivo:
            escritor = csv.DictWriter(arquivo, fieldnames=CSV_CAMPOS)
            if not existe:
                escritor.writeheader()
            escritor.writerow(linha)

        if torneio:
            resultado = dict(linha)
            resultado.update({
                "rodada": jogo.rodada_torneio,
                "pontos_brancas": 1 if vencedor == "EMPATE" else 3 if vencedor == "BRANCAS" else 0,
                "pontos_pretas": 1 if vencedor == "EMPATE" else 3 if vencedor == "PRETAS" else 0,
            })
            existe = os.path.exists(CSV_TORNEIO) and os.path.getsize(CSV_TORNEIO) > 0
            with open(CSV_TORNEIO, "a", newline="", encoding="utf-8") as arquivo:
                escritor = csv.DictWriter(arquivo, fieldnames=CSV_TORNEIO_CAMPOS)
                if not existe:
                    escritor.writeheader()
                escritor.writerow(resultado)




# Ambiente do jogo: guarda o tabuleiro, o turno e o histórico da partida
class Othello:
    def __init__(self):
        self.partida_id = 0
        self.reiniciar()

    def reiniciar(self):
        """Volta para a posição inicial. O partida_id muda para descartar jogadas de agentes antigos."""
        self.partida_id += 1
        self.tabuleiro = [[VAZIO] * TAMANHO for _ in range(TAMANHO)]
        self.tabuleiro[3][3] = BRANCA
        self.tabuleiro[3][4] = PRETA
        self.tabuleiro[4][3] = PRETA
        self.tabuleiro[4][4] = BRANCA
        self.jogador_atual = PRETA  # as pretas sempre começam
        self.finalizado = False
        self.historico = []  # memória da partida: todas as jogadas e passes
        self.ultima_jogada = None
        self.ultima_acao = None
        self.aviso = ""
        self.movimentos_por_cor = {PRETA: 0, BRANCA: 0}
        self.tempo_por_cor = {PRETA: 0.0, BRANCA: 0.0}
        self.inicio_turno = time.perf_counter()
        self.nomes_jogadores = {PRETA: "Player", BRANCA: "Player"}
        self.registrada = False
        self.rodada_torneio = ""
        self.em_torneio = False

    def configurar_jogadores(self, brancas, pretas, rodada="", em_torneio=False):
        self.nomes_jogadores = {BRANCA: brancas, PRETA: pretas}
        self.rodada_torneio = rodada
        self.em_torneio = em_torneio

    def movimentos_validos(self):
        return listar_movimentos_validos(self.tabuleiro, self.jogador_atual)

    def calcular_fim(self) -> bool:
        """A partida acaba quando nenhum dos 2 jogadores tem jogada (inclui tabuleiro cheio)."""
        return (not listar_movimentos_validos(self.tabuleiro, PRETA)
                and not listar_movimentos_validos(self.tabuleiro, BRANCA))

    def descrever_tabuleiro(self) -> str:
        linhas = ["    A B C D E F G H"]
        for l in range(TAMANHO):
            simbolos = " ".join(SIMBOLO[self.tabuleiro[l][c]] for c in range(TAMANHO))
            linhas.append(f" {l + 1}  {simbolos}")

        pretas, brancas = contar_pecas(self.tabuleiro)
        linhas.append("Legenda: P = pretas, B = brancas, . = vazio")
        linhas.append(f"Placar: Pretas {pretas} x {brancas} Brancas")
        if self.finalizado:
            linhas.append("Vez de: ninguém (partida terminada)")
        else:
            linhas.append(f"Vez de: {NOME_COR[self.jogador_atual]}")

        recentes = self.historico[-HISTORICO_NO_PROMPT:]
        if recentes:
            texto = "; ".join(f"{NOME_COR[h['jogador']]} {h['jogada']}" for h in recentes)
            linhas.append(f"Últimas jogadas: {texto}")
        return "\n".join(linhas)

    def descrever_status(self) -> str:
        pretas, brancas = contar_pecas(self.tabuleiro)
        self.finalizado = self.calcular_fim()

        if not self.finalizado:
            return (f"STATUS: em_andamento | Vez de: {NOME_COR[self.jogador_atual]} | "
                    f"Placar: Pretas {pretas} x {brancas} Brancas")

        if pretas > brancas:
            resultado = "Vencedor: PRETAS"
        elif brancas > pretas:
            resultado = "Vencedor: BRANCAS"
        else:
            resultado = "Resultado: EMPATE"
        return f"STATUS: fim_de_jogo | {resultado} | Placar final: Pretas {pretas} x {brancas} Brancas"

    def executar_jogada(self, move: str, explicacao: str = "") -> str:
        """Aplica a jogada do jogador da vez, vira as peças e passa o turno."""
        if self.finalizado:
            return "Erro: a partida já terminou."

        posicao = de_notacao(move)
        if posicao is None:
            return f"Erro: jogada '{move}' em formato inválido. Use letra A-H e número 1-8, ex: D3."

        movimentos = self.movimentos_validos()
        if posicao not in movimentos:
            validas = ", ".join(para_notacao(p) for p in movimentos)
            return f"Erro: {para_notacao(posicao)} não é válida para as {NOME_COR[self.jogador_atual]}. Jogadas válidas: {validas}"

        jogador = self.jogador_atual
        viradas = movimentos[posicao]
        self.tempo_por_cor[jogador] += max(0.0, time.perf_counter() - self.inicio_turno)
        self.movimentos_por_cor[jogador] += 1

        # Coloca a peça e inverte as cores das peças capturadas
        self.tabuleiro[posicao[0]][posicao[1]] = jogador
        for l, c in viradas:
            self.tabuleiro[l][c] = jogador

        self.ultima_jogada = posicao
        self.ultima_acao = {"jogador": jogador, "jogada": posicao, "viradas": len(viradas), "explicacao": explicacao}
        self.historico.append({"jogador": jogador, "jogada": para_notacao(posicao), "viradas": len(viradas)})
        self.aviso = ""

        # Passa o turno: o adversário joga se tiver jogada, senão o mesmo jogador joga de novo
        adversario = -jogador
        if listar_movimentos_validos(self.tabuleiro, adversario):
            self.jogador_atual = adversario
        elif listar_movimentos_validos(self.tabuleiro, jogador):
            self.aviso = f"As {NOME_COR[adversario]} não têm jogadas válidas e passaram a vez."
            self.historico.append({"jogador": adversario, "jogada": "PASSOU", "viradas": 0})
        else:
            self.finalizado = True
        self.inicio_turno = time.perf_counter()

        return f"{PREFIXO_JOGADA_OK}: {NOME_COR[jogador]} jogou {para_notacao(posicao)} e virou {len(viradas)} peça(s)."

    def snapshot(self) -> dict:
        """Cópia do estado para a interface desenhar sem segurar o lock."""
        return {
            "tabuleiro": [lin[:] for lin in self.tabuleiro],
            "jogador_atual": self.jogador_atual,
            "finalizado": self.finalizado,
            "ultima_jogada": self.ultima_jogada,
            "ultima_acao": dict(self.ultima_acao) if self.ultima_acao else None,
            "aviso": self.aviso,
            "pecas": contar_pecas(self.tabuleiro),
            "validas": [] if self.finalizado else list(self.movimentos_validos().keys()),
            "nomes_jogadores": dict(self.nomes_jogadores),
            "rodada_torneio": self.rodada_torneio,
        }

# Instância única do jogo, compartilhada pela interface e pelas ferramentas
JOGO = Othello()




# Ferramentas do jogo (as mesmas usadas pelo agente e pelo script de execução)
@tool
def get_board_state() -> str:
    """
    Função de observação: retorna o estado atual do tabuleiro 8x8.
    Legenda: 'P' = peça preta, 'B' = peça branca, '.' = casa vazia. Colunas A-H e linhas 1-8.
    Também informa de quem é a vez, o placar e as últimas jogadas da partida.
    """
    with JOGO_LOCK:
        return JOGO.descrever_tabuleiro()

@tool
def get_valid_moves() -> str:
    """
    Função de consulta de regras: retorna as jogadas legais do jogador da vez, com a
    quantidade de peças que cada uma vira. Só jogadas desta lista podem ser executadas.
    """
    with JOGO_LOCK:
        if JOGO.finalizado:
            return "A partida terminou, não há jogadas válidas."
        movimentos = JOGO.movimentos_validos()
        dados = {
            "jogador": NOME_COR[JOGO.jogador_atual],
            "jogadas_validas": {para_notacao(p): len(v) for p, v in movimentos.items()},
        }
    return json.dumps(dados, ensure_ascii=False)

@tool
def make_move(move: str, explicacao: str = "") -> str:
    """
    Função de ação: executa a jogada do jogador da vez, vira as peças capturadas e passa o turno.

    Args:
        move: Casa escolhida em notação letra+número (ex: 'D3'). Precisa estar em get_valid_moves.
        explicacao: Motivo curto da escolha, mostrado na interface. Se não houver, omita este campo.
    """
    with JOGO_LOCK:
        return JOGO.executar_jogada(move, explicacao)

@tool
def get_game_status() -> str:
    """
    Função de verificação de término: retorna 'em_andamento' ou 'fim_de_jogo'.
    Quando acabou, informa o vencedor (ou empate) e o placar final.
    """
    with JOGO_LOCK:
        return JOGO.descrever_status()

# Ferramenta de heurística (guia o raciocínio da LLM para ela não alucinar)
@tool
def avaliar_jogadas_heuristica() -> str:
    """
    Avalia as jogadas válidas do jogador da vez com heurísticas do Othello e devolve um ranking.
    Critérios: 1) cantos têm prioridade máxima; 2) jogadas perigosas (casas ao lado de um canto vazio)
    devem ser evitadas; 3) se nenhum desses for relevante, prioriza o maior número de peças viradas.
    """
    with JOGO_LOCK:
        if JOGO.finalizado:
            return "ANÁLISE HEURÍSTICA: a partida terminou, não há jogadas para avaliar."
        ranking = avaliar_jogadas(JOGO.tabuleiro, JOGO.jogador_atual)
        nome_vez = NOME_COR[JOGO.jogador_atual]

    if not ranking:
        return "ANÁLISE HEURÍSTICA: nenhuma jogada válida para o jogador da vez."

    cantos = [a["jogada"] for a in ranking if a["categoria"] == "CANTO"]
    perigosas = [a["jogada"] for a in ranking if a["categoria"] == "PERIGOSA"]

    linhas = [
        f"ANÁLISE HEURÍSTICA (vez das {nome_vez})",
        f"Cantos disponíveis: {', '.join(cantos) if cantos else 'nenhum'}",
        f"Jogadas perigosas: {', '.join(perigosas) if perigosas else 'nenhuma'}",
        "Ranking (melhor primeiro):",
    ]
    for i, a in enumerate(ranking[:TOP_JOGADAS_NO_PROMPT], start=1):
        linhas.append(
            f"{i}. {a['jogada']} | {a['categoria']} | vira {a['viradas']} | "
            f"adversário fica com {a['mobilidade_adversario']} jogada(s) | pontos {a['pontos']}"
        )
    linhas.append(f"RECOMENDAÇÃO HEURÍSTICA: {explicar_avaliacao(ranking[0])}")
    return "\n".join(linhas)




# Script de execução do jogo (roda depois da jogada de QUALQUER jogador, humano ou agente)
def processar_jogada(move: str, explicacao: str = "") -> str:
    """
    Fluxo: make_move (captura e vira as peças) -> get_board_state (placar atualizado)
    -> get_game_status (condição de término) -> get_valid_moves (libera o próximo jogador).
    """
    resultado = make_move.invoke({"move": move, "explicacao": explicacao})
    print(f"\n[Ferramenta make_move]: {resultado}")
    if not resultado.startswith(PREFIXO_JOGADA_OK):
        return resultado

    print(f"[Ferramenta get_board_state]:\n{get_board_state.invoke({})}")

    status = get_game_status.invoke({})
    print(f"[Ferramenta get_game_status]: {status}")
    if "fim_de_jogo" in status:
        with JOGO_LOCK:
            if not JOGO.registrada:
                registrar_partida(JOGO, JOGO.em_torneio)
                JOGO.registrada = True
                print(f"[CSV] Partida {JOGO.partida_id} registrada em {CSV_GERAL}.")

    # Se o jogo não acabou, consulta as próximas jogadas válidas e libera o turno
    if "em_andamento" in status:
        print(f"[Ferramenta get_valid_moves]: {get_valid_moves.invoke({})}")

    return resultado




# Estado do Grafo, ou seja, qual nó está ativo
class EstadoEquipe(MessagesState):
    proximo: str  # Nome do nó para onde o fluxo vai a seguir
    analise_heuristica: str  # Resultado da heurística, repassado exatamente como veio da ferramenta
    jogada_escolhida: str  # Jogada decidida pelo estrategista (ex: 'D3')
    explicacao: str  # Motivo da jogada, mostrado na interface
    jogada_executada: bool  # True se o executor jogou mesmo nesta rodada
    partida_id: int  # Identifica a partida, evita jogar em um jogo que já foi reiniciado
    cor_agente: int  # Cor com a qual este agente está jogando
    inicio_turno: float  # Horário em que o turno começou, para garantir o tempo mínimo de 0.5s

# Schema de decisão do Estrategista, via Pydantic
class Decisao(BaseModel):
    jogada: str = Field(
        description="Jogada escolhida, SOMENTE uma das jogadas válidas, no formato letra+número (ex: 'D3')."
    )
    explicacao: str = Field(
        description="Explicação breve (1 a 2 frases, em português) do motivo da jogada escolhida."
    )




# Agente ReAct
agente_observador = create_react_agent(
    model=llm,
    tools=[get_board_state, get_valid_moves, get_game_status, avaliar_jogadas_heuristica],
    prompt=(
        "Você é o especialista em Observação do jogo de Othello. Sua função é enxergar o estado da partida "
        "e levantar as melhores jogadas com as ferramentas.\n"
        "REGRAS:\n"
        "1. Chame cada ferramenta UMA vez: 'get_board_state', 'get_valid_moves', 'get_game_status' "
        "e 'avaliar_jogadas_heuristica'.\n"
        "2. Use somente os dados retornados pelas ferramentas, NUNCA invente posições ou jogadas.\n"
        "3. Você NÃO executa jogadas, isso é função do executor. Depois de consultar tudo, "
        "responda apenas com uma frase confirmando que a análise foi concluída."
    )
)




# Nós Agentes do Grafo

# Mantém só as últimas mensagens para economizar tokens, sempre começando por uma mensagem humana
def mensagens_recentes(mensagens, limite: int = 8):
    recentes = mensagens[-limite:]
    for i, msg in enumerate(recentes):
        if getattr(msg, "type", "") == "human":
            return recentes[i:]
    for msg in reversed(mensagens):
        if getattr(msg, "type", "") == "human":
            return [msg]
    return recentes

# Função genérica para criar agentes ReAct
def criar_no_agente(nome_agente: str, agente_react):
    def no(state: EstadoEquipe):
        print(f"\n[Nó Ativo]: {nome_agente.upper()}")

        try:
            resultado = agente_react.invoke({"messages": mensagens_recentes(state["messages"])})
        except Exception as e:
            # Mostra o erro (ex: limite de tokens da Groq) e deixa o estrategista consultar a heurística direto
            print(f"\n[{nome_agente.upper()}] Erro ao executar o agente: {e}")
            return {"messages": [AIMessage(content=f"Erro no agente {nome_agente}: {e}", name=nome_agente)]}

        atualizacao = {}
        texto_analise = ""

        # Inspeciona as mensagens para identificar chamadas de ferramenta
        for msg in resultado.get("messages", []):
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"[Ferramenta Chamada pelo {nome_agente.upper()}]: {tc.get('name')} | Argumentos: {tc.get('args')}")
            elif getattr(msg, "type", "") == "tool":
                print(f"[Retorno da Ferramenta ({getattr(msg, 'name', 'tool')})]: {msg.content}")
                conteudo = str(msg.content)

                # Guarda o resultado da heurística exatamente como veio
                if getattr(msg, "name", "") == "avaliar_jogadas_heuristica" and conteudo.startswith("ANÁLISE HEURÍSTICA"):
                    texto_analise = conteudo

        ultima_msg = resultado["messages"][-1]

        # Passa o resultado da ferramenta exatamente como veio, para a LLM não resumir os dados
        if texto_analise:
            conteudo_resposta = texto_analise
            atualizacao["analise_heuristica"] = texto_analise
        else:
            conteudo_resposta = str(ultima_msg.content) or "Análise concluída."

        atualizacao["messages"] = [AIMessage(content=conteudo_resposta, name=nome_agente)]
        return atualizacao
    return no

# Criação dos agentes
no_observador = criar_no_agente("observador", agente_observador)

# Nó Estrategista: a LLM analisa o que a heurística mostrou e DECIDE a jogada
def no_estrategista(state: EstadoEquipe):
    print("\n[Nó Ativo]: ESTRATEGISTA")

    # Se o observador falhou e não trouxe a análise, consulta a heurística direto
    analise = state.get("analise_heuristica") or avaliar_jogadas_heuristica.invoke({})

    with JOGO_LOCK:
        validas = [para_notacao(p) for p in JOGO.movimentos_validos()]
        ranking = avaliar_jogadas(JOGO.tabuleiro, JOGO.jogador_atual) if validas else []
        tabuleiro_texto = JOGO.descrever_tabuleiro()
        nome_vez = NOME_COR[JOGO.jogador_atual]

    if not validas:
        return {
            "jogada_escolhida": "",
            "explicacao": "",
            "messages": [AIMessage(content="Não há jogadas válidas para decidir.", name="estrategista")],
        }

    instrucao = (
        f"Você é o estrategista de Othello e está jogando com as {nome_vez}. "
        "Escolha UMA jogada usando a análise heurística.\n\n"
        "REGRAS DE DECISÃO:\n"
        "1. Escolha SOMENTE uma jogada da lista de jogadas válidas, nunca invente posições.\n"
        "2. Prioridade 1: cantos (A1, H1, A8, H8), pois nunca podem ser virados.\n"
        "3. Prioridade 2: evite jogadas PERIGOSAS (casas ao lado de um canto vazio), a não ser que sejam as únicas.\n"
        "4. Se nenhum desses for relevante, escolha a jogada que vira mais peças e deixa menos opções ao adversário.\n"
        "5. Explique em 1 ou 2 frases curtas, em português, por que escolheu a jogada."
    )
    contexto = f"{tabuleiro_texto}\n\nJOGADAS VÁLIDAS: {', '.join(validas)}\n\n{analise}"

    try:
        llm_estruturado = llm.with_structured_output(Decisao)
        decisao = llm_estruturado.invoke([("system", instrucao), ("human", contexto)])
        jogada = decisao.jogada.strip().upper()
        explicacao = decisao.explicacao.strip()

        # Trava: se a LLM alucinar uma jogada fora da lista, cai para a heurística
        if jogada not in validas:
            raise ValueError(f"a LLM sugeriu '{jogada}', que não está entre as jogadas válidas")
    except Exception as e:
        # Mostra o erro (ex: limite de tokens da Groq) em vez de esconder
        print(f"\n[Estrategista] Erro ao decidir a jogada, usando a heurística: {e}")
        jogada = ranking[0]["jogada"]
        explicacao = f"[Heurística] {explicar_avaliacao(ranking[0])}"

    print(f"[Estrategista Decisão]: {jogada} | {explicacao}")
    return {
        "jogada_escolhida": jogada,
        "explicacao": explicacao,
        "messages": [AIMessage(content=f"Jogada escolhida: {jogada}. {explicacao}", name="estrategista")],
    }

# Nó Executor: ação crítica, então não depende da LLM (usa a ferramenta make_move direto)
def no_executor(state: EstadoEquipe):
    print("\n[Nó Ativo]: EXECUTOR")

    # Garante o tempo mínimo de 0.5s por jogada, mesmo que a LLM responda rápido
    restante = DELAY_AGENTE - (time.time() - state.get("inicio_turno", time.time()))
    if restante > 0:
        time.sleep(restante)

    with JOGO_LOCK:
        turno_valido = (
            JOGO.partida_id == state.get("partida_id")
            and JOGO.jogador_atual == state.get("cor_agente")
            and not JOGO.finalizado
        )
        if turno_valido:
            resultado = processar_jogada(state.get("jogada_escolhida", ""), state.get("explicacao", ""))
        else:
            resultado = "Jogada descartada: a partida mudou enquanto o agente pensava."

    return {
        "jogada_executada": resultado.startswith(PREFIXO_JOGADA_OK),
        "messages": [AIMessage(content=resultado, name="executor")],
    }

# Nó Supervisor
def no_supervisor(state: EstadoEquipe):
    ultimo_agente = None
    passos = 0

    # Olha só a rodada atual, para na última mensagem do sistema
    for msg in reversed(state["messages"]):
        if getattr(msg, "type", "") == "human":
            break
        nome = getattr(msg, "name", None)
        if nome in AGENTES:
            passos += 1
            if ultimo_agente is None:
                ultimo_agente = nome

    # Fluxo fixo observador -> estrategista -> executor. A LLM decide a JOGADA, não o caminho do grafo
    if passos >= MAX_PASSOS_POR_RODADA:
        print(f"\n[Supervisor Guardrail]: Limite de {MAX_PASSOS_POR_RODADA} agentes por rodada. Forçando 'FIM'.")
        proximo_no = "FIM"
    elif passos == 0:
        proximo_no = "observador"
    elif ultimo_agente == "observador":
        proximo_no = "estrategista"
    elif ultimo_agente == "estrategista" and state.get("jogada_escolhida"):
        proximo_no = "executor"
    else:
        proximo_no = "FIM"

    print(f"\n[Supervisor Decisão]: Próximo nó -> '{proximo_no}'")
    return {"proximo": proximo_no}

# Montagem do Grafo Multiagente
builder = StateGraph(EstadoEquipe)

# Adiciona Nós
builder.add_node("supervisor", no_supervisor)
builder.add_node("observador", no_observador)
builder.add_node("estrategista", no_estrategista)
builder.add_node("executor", no_executor)

# Entrada Principal
builder.add_edge(START, "supervisor")

# Aresta Condicional
builder.add_conditional_edges(
    "supervisor",
    lambda state: state["proximo"],
    {
        "observador": "observador",
        "estrategista": "estrategista",
        "executor": "executor",
        "FIM": END
    }
)

# Arestas de Retorno ao Supervisor
builder.add_edge("observador", "supervisor")
builder.add_edge("estrategista", "supervisor")
builder.add_edge("executor", "supervisor")

# Instância do gerenciador de memória em RAM
memoria = MemorySaver()

# Compilação do Grafo com memória
app = builder.compile(checkpointer=memoria)

# Função que exibe o grafo
def exibir_grafo(app_compilado):
    print("\n--- Estrutura em Grafo (Mermaid) ---")
    print(app_compilado.get_graph().draw_mermaid())
    print("------------------------------------\n")




# Função que roda o turno de UM agente (chamada em uma thread, para a interface não travar)
def jogar_turno_agente(partida_id: int, cor: int, tipo_agente=TIPO_AGENTE_LLM):
    """
    Executa o agente configurado para a cor. O agente LLM mantém memória no LangGraph;
    o Minimax trabalha apenas com o estado atual do tabuleiro.
    """
    if tipo_agente == TIPO_AGENTE_MINIMAX:
        with JOGO_LOCK:
            if JOGO.partida_id != partida_id or JOGO.jogador_atual != cor or JOGO.finalizado:
                return
            tabuleiro = [linha[:] for linha in JOGO.tabuleiro]
        jogada, explicacao = escolher_jogada_minimax(tabuleiro, cor)
        if jogada:
            time.sleep(DELAY_AGENTE)
            with JOGO_LOCK:
                if JOGO.partida_id == partida_id and JOGO.jogador_atual == cor and not JOGO.finalizado:
                    processar_jogada(jogada, explicacao)
        return

    config = {"configurable": {"thread_id": f"partida_{partida_id}_{NOME_COR[cor]}"}}
    executada = False

    try:
        estado_final = app.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=f"[SISTEMA]: É a vez das {NOME_COR[cor]}. Observe o tabuleiro, "
                                "analise as jogadas e execute a melhor. Cada agente executa SOMENTE a sua função."
                    )
                ],
                "proximo": "",
                "analise_heuristica": "",
                "jogada_escolhida": "",
                "explicacao": "",
                "jogada_executada": False,
                "partida_id": partida_id,
                "cor_agente": cor,
                "inicio_turno": time.time(),
            },
            config=config
        )
        executada = estado_final.get("jogada_executada", False)
    except Exception as e:
        print(f"\n[Agente {NOME_COR[cor]}] Erro ao concluir o turno: {e}")

    # Garantia de progresso: se o fluxo falhou, joga a melhor jogada da heurística
    if not executada:
        with JOGO_LOCK:
            if JOGO.partida_id == partida_id and JOGO.jogador_atual == cor and not JOGO.finalizado:
                ranking = avaliar_jogadas(JOGO.tabuleiro, cor)
                if ranking:
                    print(f"\n[Fallback]: fluxo da LLM falhou, jogando pela heurística: {ranking[0]['jogada']}")
                    time.sleep(DELAY_AGENTE)
                    processar_jogada(ranking[0]["jogada"], f"[Heurística] {explicar_avaliacao(ranking[0])}")




# Funções auxiliares da interface
def quebrar_texto(texto: str, fonte, largura_max: int):
    """Quebra um texto em linhas que cabem na largura informada."""
    linhas, atual = [], ""
    for palavra in texto.split():
        teste = f"{atual} {palavra}".strip()
        if fonte.size(teste)[0] <= largura_max:
            atual = teste
        else:
            if atual:
                linhas.append(atual)
            atual = palavra
    if atual:
        linhas.append(atual)
    return linhas

def desenhar_circulo_tracejado(superficie, cor, centro, raio, espessura=3, tracos=14):
    """Pygame não tem círculo tracejado, então desenha vários pequenos arcos."""
    passo = 2 * math.pi / tracos
    for i in range(tracos):
        inicio = i * passo
        fim = inicio + passo * 0.55
        meio = (inicio + fim) / 2
        pontos = [
            (centro[0] + raio * math.cos(a), centro[1] + raio * math.sin(a))
            for a in (inicio, meio, fim)
        ]
        pygame.draw.lines(superficie, cor, False, pontos, espessura)




# Interface Pygame
class Interface:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Othello - Agentes Inteligentes (LangGraph)")
        self.tela = pygame.display.set_mode((LARGURA, ALTURA))
        self.relogio = pygame.time.Clock()

        self.fonte_titulo = pygame.font.SysFont("arial", 64, bold=True)
        self.fonte_grande = pygame.font.SysFont("arial", 30, bold=True)
        self.fonte_media = pygame.font.SysFont("arial", 21, bold=True)
        self.fonte_texto = pygame.font.SysFont("arial", 18)
        self.fonte_pequena = pygame.font.SysFont("arial", 15, bold=True)

        self.tela_atual = "menu"
        self.modo = None
        self.cor_humano = PRETA
        self.tipo_agente_humano = TIPO_AGENTE_MINIMAX
        self.agentes_por_cor = {BRANCA: TIPO_AGENTE_LLM, PRETA: TIPO_AGENTE_MINIMAX}
        self.thread_agente = None
        self.thread_torneio = None
        self.torneio_concluido = False
        self.torneio_erro = ""
        self.torneio_rodada = 0
        self.pontuacao_torneio = {TIPO_AGENTE_LLM: 0, TIPO_AGENTE_MINIMAX: 0}
        self.resultados_torneio = []
        self.botoes = []  # (retângulo, ação), refeito a cada quadro
        self.rodando = True

    # Controle de partida
    def agente_controla(self, cor: int) -> bool:
        if self.modo == "agente_agente":
            return True
        if self.modo == "humano_agente":
            return cor != self.cor_humano
        return self.modo == "torneio"

    def escolhendo_cor(self) -> bool:
        return False

    def iniciar_partida(self, modo: str):
        self.modo = modo
        if modo == "humano_agente":
            jogadores = {
                self.cor_humano: "Humano",
                -self.cor_humano: self.tipo_agente_humano,
            }
        elif modo == "agente_agente":
            jogadores = dict(self.agentes_por_cor)
        else:
            jogadores = {BRANCA: "Humano 2", PRETA: "Humano 1"}
        self.tela_atual = "partida"
        with JOGO_LOCK:
            JOGO.reiniciar()
            JOGO.configurar_jogadores(jogadores[BRANCA], jogadores[PRETA])
        print(f"\n[INFORMAÇÃO] Nova partida iniciada no modo '{modo}'.")

    def executar_acao(self, acao: str):
        if acao == "modo_humano":
            self.modo = "humano_agente"
            self.tela_atual = "config_humano"
        elif acao == "modo_agentes":
            self.modo = "agente_agente"
            self.tela_atual = "config_agentes"
        elif acao == "modo_humano_humano":
            self.iniciar_partida("humano_humano")
        elif acao == "modo_torneio":
            self.iniciar_torneio()
        elif acao == "alternar_cor_humano":
            self.cor_humano = -self.cor_humano
        elif acao == "alternar_agente_humano":
            self.tipo_agente_humano = (
                TIPO_AGENTE_MINIMAX if self.tipo_agente_humano == TIPO_AGENTE_LLM else TIPO_AGENTE_LLM
            )
        elif acao == "alternar_agente_brancas":
            atual = self.agentes_por_cor[BRANCA]
            self.agentes_por_cor[BRANCA] = (
                TIPO_AGENTE_MINIMAX if atual == TIPO_AGENTE_LLM else TIPO_AGENTE_LLM
            )
        elif acao == "alternar_agente_pretas":
            atual = self.agentes_por_cor[PRETA]
            self.agentes_por_cor[PRETA] = (
                TIPO_AGENTE_MINIMAX if atual == TIPO_AGENTE_LLM else TIPO_AGENTE_LLM
            )
        elif acao == "iniciar_config_humano":
            self.iniciar_partida("humano_agente")
        elif acao == "iniciar_config_agentes":
            self.iniciar_partida("agente_agente")
        elif acao == "cor_preta":
            self.cor_humano = PRETA
        elif acao == "cor_branca":
            self.cor_humano = BRANCA
        elif acao == "reiniciar":
            with JOGO_LOCK:
                JOGO.reiniciar()
                if self.modo == "humano_agente":
                    nomes = {self.cor_humano: "Humano", -self.cor_humano: self.tipo_agente_humano}
                    JOGO.configurar_jogadores(nomes[BRANCA], nomes[PRETA])
                elif self.modo == "agente_agente":
                    JOGO.configurar_jogadores(self.agentes_por_cor[BRANCA], self.agentes_por_cor[PRETA])
                elif self.modo == "humano_humano":
                    JOGO.configurar_jogadores("Humano 2", "Humano 1")
        elif acao == "menu":
            # Reinicia o jogo para descartar qualquer jogada de agente que ainda esteja pensando
            with JOGO_LOCK:
                JOGO.reiniciar()
            self.tela_atual = "menu"
        elif acao == "sair":
            self.rodando = False

    def iniciar_torneio(self):
        if self.thread_torneio is not None and self.thread_torneio.is_alive():
            return
        self.modo = "torneio"
        self.tela_atual = "torneio"
        self.torneio_concluido = False
        self.torneio_erro = ""
        self.torneio_rodada = 0
        self.pontuacao_torneio = {TIPO_AGENTE_LLM: 0, TIPO_AGENTE_MINIMAX: 0}
        self.resultados_torneio = []
        try:
            iniciar_csv_torneio()
        except OSError as erro:
            self.torneio_erro = str(erro)
            self.torneio_concluido = True
            return
        self.thread_torneio = threading.Thread(target=self.executar_torneio_seguro, daemon=True)
        self.thread_torneio.start()

    def executar_torneio_seguro(self):
        try:
            self.executar_torneio()
        except Exception as erro:
            self.torneio_erro = str(erro)
        finally:
            self.torneio_concluido = True

    def executar_torneio(self):
        agente_a, agente_b = TIPO_AGENTE_LLM, TIPO_AGENTE_MINIMAX
        for rodada in range(1, 7):
            brancas = agente_a if rodada % 2 == 1 else agente_b
            pretas = agente_b if brancas == agente_a else agente_a
            with JOGO_LOCK:
                JOGO.reiniciar()
                JOGO.configurar_jogadores(brancas, pretas, rodada=rodada, em_torneio=True)
                partida_id = JOGO.partida_id

            while True:
                with JOGO_LOCK:
                    if JOGO.finalizado:
                        pretas_pecas, brancas_pecas = contar_pecas(JOGO.tabuleiro)
                        break
                    cor = JOGO.jogador_atual
                    tipo = JOGO.nomes_jogadores[cor]
                jogar_turno_agente(partida_id, cor, tipo)

            if brancas_pecas > pretas_pecas:
                vencedor_cor = BRANCA
            elif pretas_pecas > brancas_pecas:
                vencedor_cor = PRETA
            else:
                vencedor_cor = 0
            if vencedor_cor == 0:
                self.pontuacao_torneio[agente_a] += 1
                self.pontuacao_torneio[agente_b] += 1
                texto_resultado = "Empate"
            else:
                vencedor = brancas if vencedor_cor == BRANCA else pretas
                self.pontuacao_torneio[vencedor] += 3
                texto_resultado = f"Venceu {vencedor}"
            self.resultados_torneio.append(
                f"Partida {rodada}: {brancas} (B) x {pretas} (P) — {texto_resultado}"
            )
            self.torneio_rodada = rodada

    def atualizar(self):
        """Dispara o agente configurado quando é a vez de uma peça controlada por ele."""
        if self.tela_atual != "partida" or self.escolhendo_cor():
            return

        with JOGO_LOCK:
            finalizado = JOGO.finalizado
            vez = JOGO.jogador_atual
            partida_id = JOGO.partida_id

        agente_rodando = self.thread_agente is not None and self.thread_agente.is_alive()
        if not finalizado and self.agente_controla(vez) and not agente_rodando:
            tipo = self.agentes_por_cor[vez] if self.modo == "agente_agente" else self.tipo_agente_humano
            self.thread_agente = threading.Thread(
                target=jogar_turno_agente,
                args=(partida_id, vez, tipo),
                daemon=True
            )
            self.thread_agente.start()

    # Eventos
    def tratar_clique(self, posicao):
        for retangulo, acao in self.botoes:
            if retangulo.collidepoint(posicao):
                self.executar_acao(acao)
                return
        if self.tela_atual == "partida":
            self.clicar_tabuleiro(posicao)

    def clicar_tabuleiro(self, posicao):
        x, y = posicao
        if self.escolhendo_cor():
            return
        if not (TABULEIRO_X <= x < TABULEIRO_X + TAM_TABULEIRO and TABULEIRO_Y <= y < TABULEIRO_Y + TAM_TABULEIRO):
            return

        coluna = (x - TABULEIRO_X) // TAM_CASA
        linha = (y - TABULEIRO_Y) // TAM_CASA

        with JOGO_LOCK:
            vez = JOGO.jogador_atual
            finalizado = JOGO.finalizado
            validas = JOGO.movimentos_validos()

        # Só aceita o clique na vez do humano e em uma casa válida
        if finalizado or self.agente_controla(vez) or (linha, coluna) not in validas:
            return
        processar_jogada(para_notacao((linha, coluna)))

    # Desenho
    def escrever(self, texto, fonte, cor, posicao, alinhamento="esquerda"):
        superficie = fonte.render(texto, True, cor)
        retangulo = superficie.get_rect()
        if alinhamento == "centro":
            retangulo.center = posicao
        elif alinhamento == "direita":
            retangulo.topright = posicao
        else:
            retangulo.topleft = posicao
        self.tela.blit(superficie, retangulo)

    def desenhar_botao(self, retangulo, texto, acao):
        passou_mouse = retangulo.collidepoint(pygame.mouse.get_pos())
        cor = COR_BOTAO_HOVER if passou_mouse else COR_BOTAO
        pygame.draw.rect(self.tela, cor, retangulo, border_radius=10)
        self.escrever(texto, self.fonte_media, COR_TEXTO, retangulo.center, "centro")
        self.botoes.append((retangulo, acao))

    def desenhar_peca(self, centro, cor, raio):
        pygame.draw.circle(self.tela, (10, 40, 25), (centro[0] + 2, centro[1] + 3), raio)  # sombra
        if cor == PRETA:
            pygame.draw.circle(self.tela, (25, 25, 28), centro, raio)
            pygame.draw.circle(self.tela, (70, 70, 78), centro, raio, 2)
        else:
            pygame.draw.circle(self.tela, (245, 245, 245), centro, raio)
            pygame.draw.circle(self.tela, (190, 190, 195), centro, raio, 2)

    def rotulo_jogador(self, cor: int) -> str:
        if self.agente_controla(cor):
            tipo = self.agentes_por_cor[cor] if self.modo == "agente_agente" else self.tipo_agente_humano
            return f"{tipo} ({NOME_COR[cor]})"
        if self.modo == "humano_humano":
            return f"{JOGO.nomes_jogadores[cor]} ({NOME_COR[cor]})"
        return f"Você ({NOME_COR[cor]})"

    def texto_status(self, snap) -> str:
        if snap["finalizado"]:
            return "Fim de jogo"
        if self.escolhendo_cor():
            return "Escolha a cor das suas peças no painel ao lado"
        vez = snap["jogador_atual"]
        if self.agente_controla(vez):
            return f"{self.rotulo_jogador(vez)} está pensando" + "." * (int(time.time() * 2) % 4)
        return f"Sua vez ({NOME_COR[vez]}): clique em uma casa marcada"

    def desenhar_menu(self):
        self.tela.fill(COR_FUNDO)
        centro_x = LARGURA // 2
        self.escrever("OTHELLO", self.fonte_titulo, COR_TEXTO, (centro_x, 140), "centro")
        self.escrever("Agente LLM (LangGraph) e agente Minimax", self.fonte_texto, COR_TEXTO_SUAVE, (centro_x, 195), "centro")

        # Peças decorativas
        self.desenhar_peca((centro_x - 45, 235), PRETA, 23)
        self.desenhar_peca((centro_x + 45, 235), BRANCA, 23)

        opcoes = [
            ("Humano x Agente", "modo_humano"),
            ("Agente x Agente", "modo_agentes"),
            ("Humano x Humano", "modo_humano_humano"),
            ("Torneio (6 partidas)", "modo_torneio"),
            ("Sair", "sair"),
        ]
        for i, (rotulo, acao) in enumerate(opcoes):
            self.desenhar_botao(
                pygame.Rect(centro_x - 190, 275 + i * 66, 380, 54),
                rotulo,
                acao,
            )
        self.escrever("GCC 128 - Inteligência Artificial", self.fonte_pequena, COR_TEXTO_SUAVE, (centro_x, ALTURA - 40), "centro")

    def desenhar_configuracao(self):
        self.tela.fill(COR_FUNDO)
        centro_x = LARGURA // 2
        self.escrever("CONFIGURAR PARTIDA", self.fonte_titulo, COR_TEXTO, (centro_x, 105), "centro")
        if self.tela_atual == "config_humano":
            self.escrever("Humano x Agente", self.fonte_grande, COR_DESTAQUE, (centro_x, 180), "centro")
            self.escrever(f"Suas peças: {NOME_COR[self.cor_humano]}", self.fonte_media, COR_TEXTO, (centro_x, 245), "centro")
            self.desenhar_botao(pygame.Rect(centro_x - 210, 275, 420, 56), "Alternar cor (brancas/pretas)", "alternar_cor_humano")
            self.escrever(f"Agente adversário: {self.tipo_agente_humano}", self.fonte_media, COR_TEXTO, (centro_x, 375), "centro")
            self.desenhar_botao(pygame.Rect(centro_x - 210, 405, 420, 56), "Alternar agente (LLM/Minimax)", "alternar_agente_humano")
            iniciar = "iniciar_config_humano"
        else:
            self.escrever("Agente x Agente", self.fonte_grande, COR_DESTAQUE, (centro_x, 180), "centro")
            self.escrever(f"Agente de BRANCAS: {self.agentes_por_cor[BRANCA]}", self.fonte_media, COR_TEXTO, (centro_x, 260), "centro")
            self.desenhar_botao(pygame.Rect(centro_x - 210, 290, 420, 56), "Alternar agente das brancas", "alternar_agente_brancas")
            self.escrever(f"Agente de PRETAS: {self.agentes_por_cor[PRETA]}", self.fonte_media, COR_TEXTO, (centro_x, 380), "centro")
            self.desenhar_botao(pygame.Rect(centro_x - 210, 410, 420, 56), "Alternar agente das pretas", "alternar_agente_pretas")
            iniciar = "iniciar_config_agentes"

        self.desenhar_botao(pygame.Rect(centro_x - 210, 510, 200, 56), "Iniciar", iniciar)
        self.desenhar_botao(pygame.Rect(centro_x + 10, 510, 200, 56), "Voltar", "menu")

    def desenhar_torneio(self):
        self.tela.fill(COR_FUNDO)
        with JOGO_LOCK:
            snap = JOGO.snapshot()

        self.escrever("TORNEIO DE AGENTES", self.fonte_grande, COR_TEXTO, (TABULEIRO_X, 16))
        rodada_atual = snap["rodada_torneio"] or self.torneio_rodada
        self.escrever(
            f"Partida {rodada_atual}/6  |  Concluídas: {self.torneio_rodada}/6",
            self.fonte_media, COR_DESTAQUE, (TABULEIRO_X, 58),
        )
        self.desenhar_tabuleiro(snap, mostrar_validas=False)

        painel = pygame.Rect(PAINEL_X, TABULEIRO_Y, PAINEL_L, TAM_TABULEIRO)
        pygame.draw.rect(self.tela, COR_PAINEL, painel, border_radius=10)
        nomes = snap["nomes_jogadores"]
        self.escrever("PARTIDA ATUAL", self.fonte_media, COR_DESTAQUE, (painel.x + 16, painel.y + 16))
        for indice, cor in enumerate((BRANCA, PRETA)):
            y = painel.y + 58 + indice * 48
            self.desenhar_peca((painel.x + 25, y + 10), cor, 13)
            self.escrever(
                f"{'Brancas' if cor == BRANCA else 'Pretas'}: {nomes[cor]}",
                self.fonte_texto, COR_TEXTO, (painel.x + 48, y),
            )

        pygame.draw.line(
            self.tela, COR_LINHA,
            (painel.x + 14, painel.y + 164),
            (painel.right - 14, painel.y + 164), 2,
        )
        self.escrever("CLASSIFICAÇÃO", self.fonte_media, COR_DESTAQUE, (painel.x + 16, painel.y + 180))
        self.escrever("Agente", self.fonte_pequena, COR_TEXTO_SUAVE, (painel.x + 16, painel.y + 216))
        self.escrever("Pontos", self.fonte_pequena, COR_TEXTO_SUAVE, (painel.right - 16, painel.y + 216), "direita")
        for indice, agente in enumerate((TIPO_AGENTE_LLM, TIPO_AGENTE_MINIMAX)):
            y = painel.y + 244 + indice * 38
            self.escrever(agente, self.fonte_texto, COR_TEXTO, (painel.x + 16, y))
            self.escrever(
                str(self.pontuacao_torneio[agente]),
                self.fonte_media, COR_DESTAQUE, (painel.right - 16, y - 2), "direita",
            )

        pygame.draw.line(
            self.tela, COR_LINHA,
            (painel.x + 14, painel.y + 326),
            (painel.right - 14, painel.y + 326), 2,
        )
        self.escrever("RESULTADOS", self.fonte_media, COR_DESTAQUE, (painel.x + 16, painel.y + 340))
        for i, resultado in enumerate(self.resultados_torneio[-5:]):
            texto = resultado.replace(" — ", " | ")
            linhas = quebrar_texto(texto, self.fonte_pequena, PAINEL_L - 32)
            if linhas:
                self.escrever(linhas[0], self.fonte_pequena, COR_TEXTO_SUAVE, (painel.x + 16, painel.y + 372 + i * 24))
        if self.torneio_erro:
            self.escrever(f"Erro: {self.torneio_erro}", self.fonte_pequena, COR_AVISO, (painel.x + 16, painel.bottom - 62))
        if self.torneio_concluido and not self.torneio_erro and self.torneio_rodada == 6:
            if self.pontuacao_torneio[TIPO_AGENTE_LLM] > self.pontuacao_torneio[TIPO_AGENTE_MINIMAX]:
                campeao = TIPO_AGENTE_LLM
            elif self.pontuacao_torneio[TIPO_AGENTE_MINIMAX] > self.pontuacao_torneio[TIPO_AGENTE_LLM]:
                campeao = TIPO_AGENTE_MINIMAX
            else:
                campeao = "Empate"
            self.escrever(f"Vencedor: {campeao}", self.fonte_media, COR_DESTAQUE, (painel.x + 16, painel.bottom - 62))
        if self.torneio_concluido:
            self.desenhar_botao(
                pygame.Rect(painel.x + 16, painel.bottom - 42, PAINEL_L - 32, 34),
                "Menu", "menu",
            )

    def desenhar_tabuleiro(self, snap, mostrar_validas: bool):
        moldura = pygame.Rect(TABULEIRO_X - 8, TABULEIRO_Y - 8, TAM_TABULEIRO + 16, TAM_TABULEIRO + 16)
        pygame.draw.rect(self.tela, COR_MOLDURA, moldura, border_radius=10)
        mouse = pygame.mouse.get_pos()

        for linha in range(TAMANHO):
            for coluna in range(TAMANHO):
                rect = pygame.Rect(TABULEIRO_X + coluna * TAM_CASA, TABULEIRO_Y + linha * TAM_CASA, TAM_CASA, TAM_CASA)
                valida = mostrar_validas and (linha, coluna) in snap["validas"]
                cor_casa = COR_HOVER if (valida and rect.collidepoint(mouse)) else COR_TABULEIRO
                pygame.draw.rect(self.tela, cor_casa, rect)
                pygame.draw.rect(self.tela, COR_LINHA, rect, 1)

                peca = snap["tabuleiro"][linha][coluna]
                if peca != VAZIO:
                    self.desenhar_peca(rect.center, peca, TAM_CASA // 2 - 7)

                # Círculo tracejado nas jogadas possíveis do jogador
                if valida:
                    desenhar_circulo_tracejado(self.tela, COR_VALIDA, rect.center, TAM_CASA // 2 - 10)

                # Marca a última jogada
                if snap["ultima_jogada"] == (linha, coluna):
                    pygame.draw.circle(self.tela, COR_ULTIMA, (rect.x + 10, rect.y + 10), 5)

        # Coordenadas A-H e 1-8
        for i in range(TAMANHO):
            self.escrever(COLUNAS[i], self.fonte_pequena, COR_TEXTO_SUAVE,
                          (TABULEIRO_X + i * TAM_CASA + TAM_CASA // 2, TABULEIRO_Y - 22), "centro")
            self.escrever(str(i + 1), self.fonte_pequena, COR_TEXTO_SUAVE,
                          (TABULEIRO_X - 20, TABULEIRO_Y + i * TAM_CASA + TAM_CASA // 2), "centro")

        # Resultado final por cima do tabuleiro
        if snap["finalizado"]:
            pretas, brancas = snap["pecas"]
            if pretas > brancas:
                resultado = "Vencedor: PRETAS"
            elif brancas > pretas:
                resultado = "Vencedor: BRANCAS"
            else:
                resultado = "Empate!"

            veu = pygame.Surface((TAM_TABULEIRO, TAM_TABULEIRO), pygame.SRCALPHA)
            veu.fill((0, 0, 0, 160))
            self.tela.blit(veu, (TABULEIRO_X, TABULEIRO_Y))
            centro = (TABULEIRO_X + TAM_TABULEIRO // 2, TABULEIRO_Y + TAM_TABULEIRO // 2)
            self.escrever("FIM DE JOGO", self.fonte_grande, COR_DESTAQUE, (centro[0], centro[1] - 50), "centro")
            self.escrever(resultado, self.fonte_grande, COR_TEXTO, (centro[0], centro[1]), "centro")
            self.escrever(f"Pretas {pretas} x {brancas} Brancas", self.fonte_media, COR_TEXTO, (centro[0], centro[1] + 45), "centro")

    def desenhar_painel(self, snap):
        # Contador de peças
        caixa = pygame.Rect(PAINEL_X, TABULEIRO_Y, PAINEL_L, 112)
        pygame.draw.rect(self.tela, COR_PAINEL, caixa, border_radius=10)
        pretas, brancas = snap["pecas"]
        for i, (cor, qtd) in enumerate([(PRETA, pretas), (BRANCA, brancas)]):
            y = caixa.y + 30 + i * 52
            if not snap["finalizado"] and snap["jogador_atual"] == cor:
                pygame.draw.rect(self.tela, COR_DESTAQUE, (caixa.x + 8, y - 24, PAINEL_L - 16, 48), 2, border_radius=8)
            self.desenhar_peca((caixa.x + 38, y), cor, 16)

            nome = NOME_COR[cor].capitalize()
            if not self.escolhendo_cor():
                if self.modo == "humano_humano":
                    nome = JOGO.nomes_jogadores[cor]
                elif self.agente_controla(cor):
                    nome = self.agentes_por_cor[cor] if self.modo == "agente_agente" else self.tipo_agente_humano
                else:
                    nome = "Você"
            self.escrever(nome, self.fonte_media, COR_TEXTO, (caixa.x + 66, y - 12))
            self.escrever(str(qtd), self.fonte_grande, COR_TEXTO, (caixa.right - 20, y - 18), "direita")

        # Caixa de explicação (ou escolha de cor)
        caixa2 = pygame.Rect(PAINEL_X, TABULEIRO_Y + 128, PAINEL_L, 348)
        pygame.draw.rect(self.tela, COR_PAINEL, caixa2, border_radius=10)

        if self.escolhendo_cor():
            self.escrever("Escolha a cor das suas peças", self.fonte_media, COR_DESTAQUE, (caixa2.x + 16, caixa2.y + 14))
            self.escrever("As pretas começam jogando.", self.fonte_texto, COR_TEXTO_SUAVE, (caixa2.x + 16, caixa2.y + 46))
            self.desenhar_botao(pygame.Rect(caixa2.x + 20, caixa2.y + 100, PAINEL_L - 40, 60), "Jogar de PRETAS", "cor_preta")
            self.desenhar_botao(pygame.Rect(caixa2.x + 20, caixa2.y + 180, PAINEL_L - 40, 60), "Jogar de BRANCAS", "cor_branca")
        else:
            self.escrever("Última jogada", self.fonte_media, COR_DESTAQUE, (caixa2.x + 16, caixa2.y + 14))
            acao = snap["ultima_acao"]
            if acao is None:
                self.escrever("Nenhuma jogada ainda.", self.fonte_texto, COR_TEXTO_SUAVE, (caixa2.x + 16, caixa2.y + 48))
            else:
                titulo = f"{self.rotulo_jogador(acao['jogador'])}: {para_notacao(acao['jogada'])} (virou {acao['viradas']})"
                self.escrever(titulo, self.fonte_texto, COR_TEXTO, (caixa2.x + 16, caixa2.y + 48))

                explicacao = acao["explicacao"] or "Jogada feita manualmente pelo jogador."
                linhas = quebrar_texto(explicacao, self.fonte_texto, PAINEL_L - 32)
                if len(linhas) > 10:
                    linhas = linhas[:10]
                    linhas[-1] += "..."
                for i, linha in enumerate(linhas):
                    self.escrever(linha, self.fonte_texto, COR_TEXTO_SUAVE, (caixa2.x + 16, caixa2.y + 80 + i * 22))

            # Aviso de passe de vez
            if snap["aviso"]:
                for i, linha in enumerate(quebrar_texto(snap["aviso"], self.fonte_texto, PAINEL_L - 32)[:2]):
                    self.escrever(linha, self.fonte_texto, COR_AVISO, (caixa2.x + 16, caixa2.bottom - 54 + i * 22))

        # Botões
        y_botoes = TABULEIRO_Y + TAM_TABULEIRO - 46
        if self.escolhendo_cor():
            self.desenhar_botao(pygame.Rect(PAINEL_X, y_botoes, PAINEL_L, 46), "Menu", "menu")
        else:
            metade = (PAINEL_L - 12) // 2
            self.desenhar_botao(pygame.Rect(PAINEL_X, y_botoes, metade, 46), "Menu", "menu")
            self.desenhar_botao(pygame.Rect(PAINEL_X + metade + 12, y_botoes, metade, 46), "Reiniciar", "reiniciar")

    def desenhar_partida(self):
        self.tela.fill(COR_FUNDO)
        with JOGO_LOCK:
            snap = JOGO.snapshot()

        titulos = {
            "humano_agente": "Humano x Agente",
            "agente_agente": "Agente x Agente",
            "humano_humano": "Humano x Humano",
        }
        titulo = titulos.get(self.modo, self.modo)
        self.escrever(f"OTHELLO  |  {titulo}", self.fonte_grande, COR_TEXTO, (TABULEIRO_X, 16))
        self.escrever(self.texto_status(snap), self.fonte_media, COR_DESTAQUE, (TABULEIRO_X, 58))

        # As jogadas possíveis só aparecem na vez do humano
        mostrar_validas = (
            not self.escolhendo_cor()
            and not snap["finalizado"]
            and not self.agente_controla(snap["jogador_atual"])
        )
        self.desenhar_tabuleiro(snap, mostrar_validas)
        self.desenhar_painel(snap)

    def desenhar(self):
        self.botoes = []
        if self.tela_atual == "menu":
            self.desenhar_menu()
        elif self.tela_atual in ("config_humano", "config_agentes"):
            self.desenhar_configuracao()
        elif self.tela_atual == "torneio":
            self.desenhar_torneio()
        else:
            self.desenhar_partida()

    # Loop principal
    def executar(self):
        while self.rodando:
            for evento in pygame.event.get():
                if evento.type == pygame.QUIT:
                    self.rodando = False
                elif evento.type == pygame.MOUSEBUTTONDOWN and evento.button == 1:
                    self.tratar_clique(evento.pos)

            self.atualizar()
            self.desenhar()
            pygame.display.flip()
            self.relogio.tick(30)
        pygame.quit()




# Execução Principal
if __name__ == "__main__":
    exibir_grafo(app)
    print("[INFORMAÇÃO] Escolha o modo de jogo na janela do Pygame.")

    interface = Interface()
    interface.executar()

