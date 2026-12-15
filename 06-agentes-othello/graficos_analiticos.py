import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Leitura do arquivo CSV
CAMINHO_CSV = "historico_torneio.csv"
if not os.path.exists(CAMINHO_CSV):
  print(f"Erro: Arquivo '{CAMINHO_CSV}' não encontrado.")
  exit()

df = pd.read_csv(CAMINHO_CSV)

# Tratamento de tipos de dados
df["tempo_brancas"] = df["tempo_brancas"].astype(float)
df["tempo_pretas"] = df["tempo_pretas"].astype(float)
df["qtd_movimentos_brancas"] = df["qtd_movimentos_brancas"].astype(int)
df["qtd_movimentos_pretas"] = df["qtd_movimentos_pretas"].astype(int)
df["pecas_brancas"] = df["pecas_brancas"].astype(int)
df["pecas_pretas"] = df["pecas_pretas"].astype(int)


# Identificar o nome do agente/jogador vencedor em cada partida
def definir_vencedor_nome(row):
  if row["vencedor"] == "BRANCAS":
    return row["brancas"]
  elif row["vencedor"] == "PRETAS":
    return row["pretas"]
  else:
    return "EMPATE"


df["vencedor_nome"] = df.apply(definir_vencedor_nome, axis=1)

models = ["LLM", "Minimax", "Humano"]
plt.style.use(
    "seaborn-v0_8-darkgrid"
    if "seaborn-v0_8-darkgrid" in plt.style.available
    else "default"
)

# GRÁFICO 1: Vitórias por Modelo e Cor 
vit_b = [
    len(df[(df["brancas"] == m) & (df["vencedor"] == "BRANCAS")]) for m in models
]
vit_p = [
    len(df[(df["pretas"] == m) & (df["vencedor"] == "PRETAS")]) for m in models
]

x = np.arange(len(models))
width = 0.35

plt.figure(figsize=(9, 5))
bars1 = plt.bar(
    x - width / 2,
    vit_b,
    width,
    label="Vitórias com Brancas",
    color="#4C72B0",
    edgecolor="black",
)
bars2 = plt.bar(
    x + width / 2,
    vit_p,
    width,
    label="Vitórias com Pretas",
    color="#DD8452",
    edgecolor="black",
)

plt.title(
    "Partidas Ganhas por Modelo e Cor de Peça", fontsize=14, fontweight="bold"
)
plt.xlabel("Modelo / Jogador", fontsize=11)
plt.ylabel("Número de Vitórias", fontsize=11)
plt.xticks(x, models)
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.7)

for bar in bars1:
  yval = bar.get_height()
  if yval > 0:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        yval + 0.2,
        f"{int(yval)}",
        ha="center",
        va="bottom",
        fontweight="bold",
    )
for bar in bars2:
  yval = bar.get_height()
  if yval > 0:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        yval + 0.2,
        f"{int(yval)}",
        ha="center",
        va="bottom",
        fontweight="bold",
    )

plt.tight_layout()
plt.show()

# GRÁFICO 2: Desempenho Geral por Modelo
vitorias_list = []
derrotas_list = []
empates_list = []

for m in models:
  partidas_m = df[(df["brancas"] == m) | (df["pretas"] == m)]
  v = len(df[df["vencedor_nome"] == m])
  e = len(
      df[
          (df["vencedor_nome"] == "EMPATE")
          & ((df["brancas"] == m) | (df["pretas"] == m))
      ]
  )
  d = len(partidas_m) - v - e
  vitorias_list.append(v)
  derrotas_list.append(d)
  empates_list.append(e)

x = np.arange(len(models))
w = 0.25

plt.figure(figsize=(10, 5))
b_vit = plt.bar(
    x - w,
    vitorias_list,
    w,
    label="Vitórias",
    color="#55A868",
    edgecolor="black",
)
b_der = plt.bar(
    x, derrotas_list, w, label="Derrotas", color="#C44E52", edgecolor="black"
)
b_emp = plt.bar(
    x + w, empates_list, w, label="Empates", color="#8172B0", edgecolor="black"
)

plt.title(
    "Desempenho Geral por Modelo (Vitórias, Derrotas e Empates)",
    fontsize=14,
    fontweight="bold",
)
plt.xlabel("Modelo / Jogador", fontsize=11)
plt.ylabel("Quantidade de Partidas", fontsize=11)
plt.xticks(x, models)
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.7)

for bars in [b_vit, b_der, b_emp]:
  for bar in bars:
    yval = bar.get_height()
    if yval >= 0:
      plt.text(
          bar.get_x() + bar.get_width() / 2,
          yval + 0.2,
          f"{int(yval)}",
          ha="center",
          va="bottom",
          fontweight="bold",
      )

plt.tight_layout()
plt.show()

# GRÁFICO 3: Taxa de Vitória (%) por Modelo (Vitórias / Jogos Totais)
taxas_vitoria = []
for m in models:
  jogos_totais = len(df[(df["brancas"] == m) | (df["pretas"] == m)])
  vitorias_totais = len(df[df["vencedor_nome"] == m])
  taxa = (vitorias_totais / jogos_totais * 100) if jogos_totais > 0 else 0
  taxas_vitoria.append(taxa)

plt.figure(figsize=(8, 5))
bars = plt.bar(
    models,
    taxas_vitoria,
    color=["#4C72B0", "#55A868", "#C44E52"],
    width=0.5,
    edgecolor="black",
)
plt.title(
    "Taxa de Vitória (%) por Modelo (Vitórias / Jogos Totais)",
    fontsize=14,
    fontweight="bold",
)
plt.xlabel("Modelo / Jogador", fontsize=11)
plt.ylabel("Taxa de Vitória (%)", fontsize=11)
plt.ylim(0, 110)
plt.grid(axis="y", linestyle="--", alpha=0.7)

for bar in bars:
  yval = bar.get_height()
  plt.text(
      bar.get_x() + bar.get_width() / 2,
      yval + 1.5,
      f"{yval:.1f}%",
      ha="center",
      va="bottom",
      fontweight="bold",
  )

plt.tight_layout()
plt.show()

# GRÁFICO 4: Média de Quantidade de Peças Finais por Vitória
pecas_vitoria = {m: [] for m in models}
for _, row in df.iterrows():
  v = row["vencedor_nome"]
  if v in models:
    if row["vencedor"] == "BRANCAS":
      pecas_vitoria[v].append(row["pecas_brancas"])
    elif row["vencedor"] == "PRETAS":
      pecas_vitoria[v].append(row["pecas_pretas"])

medias_pecas_vitoria = {
    m: np.mean(pecas_vitoria[m]) if len(pecas_vitoria[m]) > 0 else 0
    for m in models
}

plt.figure(figsize=(8, 5))
bars = plt.bar(
    medias_pecas_vitoria.keys(),
    medias_pecas_vitoria.values(),
    color=["#4C72B0", "#55A868", "#C44E52"],
    width=0.5,
    edgecolor="black",
)
plt.title(
    "Média de Quantidade de Peças Finais por Vitória",
    fontsize=14,
    fontweight="bold",
)
plt.xlabel("Modelo / Jogador", fontsize=11)
plt.ylabel("Média de Peças nas Vitórias", fontsize=11)
plt.grid(axis="y", linestyle="--", alpha=0.7)

for bar in bars:
  yval = bar.get_height()
  plt.text(
      bar.get_x() + bar.get_width() / 2,
      yval + 0.5,
      f"{yval:.1f}",
      ha="center",
      va="bottom",
      fontweight="bold",
  )

plt.tight_layout()
plt.show()

# GRÁFICO 5: Tempo Médio por Movimento (Segundos)
tempos_por_movimento = {m: [] for m in models}
for _, row in df.iterrows():
  b = row["brancas"]
  p = row["pretas"]
  if row["qtd_movimentos_brancas"] > 0:
    tempos_por_movimento[b].append(
        row["tempo_brancas"] / row["qtd_movimentos_brancas"]
    )
  if row["qtd_movimentos_pretas"] > 0:
    tempos_por_movimento[p].append(
        row["tempo_pretas"] / row["qtd_movimentos_pretas"]
    )

medias_tempo_mov = {
    m: np.mean(tempos_por_movimento[m]) if len(tempos_por_movimento[m]) > 0 else 0
    for m in models
}

plt.figure(figsize=(8, 5))
bars = plt.bar(
    medias_tempo_mov.keys(),
    medias_tempo_mov.values(),
    color=["#4C72B0", "#55A868", "#C44E52"],
    width=0.5,
    edgecolor="black",
)
plt.title(
    "Tempo Médio por Movimento (Segundos)", fontsize=14, fontweight="bold"
)
plt.xlabel("Modelo / Jogador", fontsize=11)
plt.ylabel("Tempo Médio por Movimento (s)", fontsize=11)
plt.grid(axis="y", linestyle="--", alpha=0.7)

for bar in bars:
  yval = bar.get_height()
  plt.text(
      bar.get_x() + bar.get_width() / 2,
      yval + 0.1,
      f"{yval:.2f}s",
      ha="center",
      va="bottom",
      fontweight="bold",
  )

plt.tight_layout()
plt.show()

# GRÁFICO 6: Quantidade Média de Movimentos por Partida
movimentos_totais = {m: [] for m in models}
for _, row in df.iterrows():
  b = row["brancas"]
  p = row["pretas"]
  movimentos_totais[b].append(row["qtd_movimentos_brancas"])
  movimentos_totais[p].append(row["qtd_movimentos_pretas"])

medias_mov = {
    m: np.mean(movimentos_totais[m]) if len(movimentos_totais[m]) > 0 else 0
    for m in models
}

plt.figure(figsize=(8, 5))
bars = plt.bar(
    medias_mov.keys(),
    medias_mov.values(),
    color=["#4C72B0", "#55A868", "#C44E52"],
    width=0.5,
    edgecolor="black",
)
plt.title(
    "Quantidade Média de Movimentos por Partida", fontsize=14, fontweight="bold"
)
plt.xlabel("Modelo / Jogador", fontsize=11)
plt.ylabel("Média de Movimentos", fontsize=11)
plt.grid(axis="y", linestyle="--", alpha=0.7)

for bar in bars:
  yval = bar.get_height()
  plt.text(
      bar.get_x() + bar.get_width() / 2,
      yval + 0.3,
      f"{yval:.1f}",
      ha="center",
      va="bottom",
      fontweight="bold",
  )

plt.tight_layout()
plt.show()