# Agentes Inteligentes para Othello

## Sobre o projeto

Este projeto implementa Othello em Python com interface Pygame. O jogo permite partidas humano-agente, agente-agente e humano-humano, além de um torneio entre agentes.

Há duas abordagens principais:

* **Agente LLM:** usa LangGraph, LangChain e Groq para decidir jogadas;
* **Agente Minimax:** usa busca adversarial com poda Alpha-Beta e uma heurística.

As partidas são registradas em CSV e analisadas por um script de gráficos.

## Arquivos esperados nesta pasta

| Arquivo | Função |
| --- | --- |
| `othello_agente.py` | Regras, interface, agentes, LangGraph e registro |
| `graficos_analiticos.py` | Análise dos históricos e gráficos |
| `Relatorio_AgentesOthellho_Diego_Gustavo.pdf` | Relatório de descrição da implementação e seus resultados |

## Arquitetura do jogo

O arquivo principal contém:

* regras de Othello;
* conversão entre coordenadas e notação;
* identificação de jogadas válidas;
* simulação de jogadas;
* contagem de peças;
* heurística de tabuleiro;
* busca Minimax com Alpha-Beta;
* agente LLM com ferramentas;
* grafo LangGraph;
* interface Pygame;
* modos de partida;
* registro em CSV.

## Agente Minimax

O agente Minimax avalia jogadas por uma função heurística que considera:

* cantos;
* casas perigosas;
* número de peças viradas;
* mobilidade do adversário;
* posição no tabuleiro.

A busca usa poda Alpha-Beta para reduzir a quantidade de estados visitados.

## Agente LLM

O agente LLM recebe o estado do jogo e uma lista de jogadas válidas. O grafo usa:

* observador;
* estrategista;
* executor;
* supervisor.

As ferramentas permitem consultar o tabuleiro, movimentos válidos, status e executar uma jogada. O modelo configurado no código é `openai/gpt-oss-20b` pela Groq.

## Interface

A interface permite quatro modos:

* Humano x Agente;
* Agente x Agente;
* Humano x Humano;
* Torneio com seis partidas.

No modo humano, o jogador clica em uma casa válida e o tabuleiro mostra as jogadas permitidas, a última jogada e as informações do turno.

## Dependências

```text
pygame
langgraph
langchain
langchain-core
langchain-groq
pydantic
matplotlib
numpy
pandas

```

## Criando o ambiente virtual

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install pygame langgraph langchain langchain-core langchain-groq pydantic matplotlib numpy pandas

```

No Linux ou macOS:

```bash
python3 -m venv venv
source venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install pygame langgraph langchain langchain-core langchain-groq pydantic matplotlib numpy pandas

```

## Configuração da Groq

Ao executar `othello_agente.py`, o programa solicita a chave da Groq com entrada segura. A chave não deve ser salva no código.

Sem chave válida, o agente LLM pode usar o mecanismo heurístico de fallback presente no projeto. Nesse caso, o jogo continua, mas a decisão não será produzida pelo modelo.

## Execução

Execute o jogo:

```bash
python othello_agente.py

```

O programa abre a janela Pygame. Escolha o modo de jogo no menu.

Depois de jogar:

```bash
python graficos_analiticos.py

```

O script de gráficos depende de `historico_geral.csv`. Sem partidas suficientes, a análise fica incompleta.

## Dados registrados

Os CSVs registram:

* tipo de jogador em cada cor;
* quantidade de movimentos;
* tempo gasto;
* vencedor;
* quantidade final de peças;
* matriz final do tabuleiro;
* dados adicionais do torneio.

## Gráficos analisados

`graficos_analiticos.py` gera visualizações de:

* vitórias por modelo e cor;
* desempenho geral;
* taxa de vitória;
* quantidade de peças em vitórias;
* tempo por modelo;
* movimentos por modelo;
* comparação entre LLM, Minimax e Humano.

## Resultados esperados

Os resultados permitem comparar:

* eficácia do Minimax;
* qualidade das decisões do LLM;
* influência da cor inicial;
* tempo gasto por agente;
* número de movimentos;
* vantagem de peças no fim.

As partidas dependem da chave da Groq, da profundidade do Minimax e das escolhas feitas. Para comparar com fairness, alterne as cores e execute várias partidas.

## Observações

* O Pygame exige uma interface gráfica.
* O modelo LLM pode variar suas respostas.
* O fallback heurístico não representa uma decisão real da LLM.
* Os CSVs são gravados no diretório do script.