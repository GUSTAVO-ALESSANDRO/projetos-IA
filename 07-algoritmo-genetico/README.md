# Algoritmo Genético

## Sobre o projeto

Este projeto usa um Algoritmo Genético para encontrar o mínimo da função:

```text
f(x) = x² - 3x + 4
x pertencente a [-10, 20]

```

O mínimo analítico ocorre em x = 1,5, onde f(x) = 1,75. O projeto representa x por cromossomos de 12 bits e usa seleção por roleta, cruzamento multiponto, mutação bit-flip, elitismo e critério de convergência.

## Arquivos esperados nesta pasta

| Arquivo | Função |
| --- | --- |
| `ag.py` | Núcleo do Algoritmo Genético |
| `metricas_ag.py` | Experimentos, tabelas e gráficos |
| `historico_geracoes.json` | Histórico de uma execução |
| `resultados_ag/` | Pasta criada pelos experimentos |
| `Relatorio_Algoritmo_Genetico_Diego_Gustavo.pdf` | Relatório de descrição da implementação e seu resultado |
| `Slide_Algoritmo_Genetico_Diego_Gustavo.pdf` | Slide para a apresentação da implementação e seus resultados |

## Como o algoritmo funciona

1. Cria indivíduos com cromossomos de 12 bits.
2. Decodifica os bits para um valor x no intervalo [-10, 20].
3. Avalia f(x).
4. Calcula fitness como `1 / (1 + f(x))`.
5. Seleciona pais por roleta proporcional ao fitness.
6. Aplica cruzamento multiponto com três cortes.
7. Aplica mutação bit-flip.
8. Preserva o melhor indivíduo por elitismo.
9. Para quando pelo menos sete indivíduos atingem o mesmo x ou quando o limite de gerações termina.

## Arquivo principal: `ag.py`

Principais funções:

| Função | Papel |
| --- | --- |
| `criar_individuo()` | Gera um cromossomo |
| `decodificar_individuo()` | Converte bits em x |
| `funcao_objetivo()` | Calcula f(x) |
| `calcular_fitness()` | Converte f(x) em aptidão |
| `avaliar_individuo()` | Calcula x, f(x), fitness e erros |
| `resumir_geracao()` | Calcula médias e melhor acumulado |
| `calcular_probabilidades()` | Calcula a roleta |
| `sortear_casal()` | Seleciona dois pais distintos |
| `cruzamento()` | Realiza cruzamento multiponto |
| `mutacao()` | Aplica mutação bit-flip |
| `criar_nova_geracao()` | Gera filhos e aplica elitismo |
| `verificar_convergencia_individuos()` | Verifica o critério de parada |
| `salvar_historico_json()` | Salva o histórico completo |
| `executar_ag()` | Executa o algoritmo |

## Arquivo de experimentos: `metricas_ag.py`

O script gera:

* métricas de 10 execuções;
* evolução do erro e do melhor indivíduo;
* análise de gerações específicas;
* curva da função com populações inicial e final;
* tabelas de mutação x cruzamento;
* tabelas de tamanho de população;
* gráficos comparativos;
* arquivos CSV e PNG na pasta `resultados_ag`.

## Dependências

O `ag.py` usa apenas bibliotecas padrão. O `metricas_ag.py` precisa de:

```text
numpy
matplotlib

```

## Criando o ambiente virtual

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy matplotlib

```

No Linux ou macOS:

```bash
python3 -m venv venv
source venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install numpy matplotlib

```

## Execução

Uma execução simples:

```bash
python ag.py

```

Esse comando imprime o resumo no terminal e salva `historico_geracoes.json`.

Executar todos os experimentos:

```bash
python metricas_ag.py

```

## Parâmetros principais

| Parâmetro | Valor padrão | Descrição |
| --- | --- | --- |
| `X_MIN` | -10 | Limite inferior |
| `X_MAX` | 20 | Limite superior |
| `NUM_BITS` | 12 | Bits por cromossomo |
| `TAM_POPULACAO` | 11 | Indivíduos por geração |
| `MAX_GERACOES` | 250 | Limite de gerações |
| `CHANCE_CRUZAMENTO` | 0,60 | Probabilidade de cruzamento |
| `TAXA_MUTACAO` | 0,01 | Probabilidade por bit |
| `NUM_CORTES` | 3 | Cortes no cruzamento |
| `MIN_IGUAIS_PARADA` | 7 | Indivíduos iguais para convergir |
| `seed` | 18 | Semente para reprodutibilidade |

## Estrutura do JSON

`historico_geracoes.json` contém:

* parâmetros utilizados;
* resumo da execução;
* evolução por geração;
* histórico completo das populações;
* cromossomos, x, f(x), fitness e erros.

## Resultados esperados

Com 12 bits, o valor x = 1,5 não é representável exatamente. A melhor aproximação tem erro de aproximadamente 0,0018. O algoritmo deve chegar muito próximo de x = 1,5 e f(x) = 1,75.

Os experimentos permitem observar:

* número de gerações necessário;
* erro em x;
* erro em f(x);
* tempo de execução;
* efeito da taxa de mutação;
* efeito da chance de cruzamento;
* efeito do tamanho da população;
* evolução do melhor indivíduo.

Os tempos variam por máquina. Para repetir os resultados de contagem, mantenha a seed.

## Observações

* A seed fixa torna os resultados determinísticas.
* A seed pode ser alterada ou definida como `None`.
* A resolução de 12 bits limita a precisão.
* Uma população menor que o critério de convergência pode chegar ao limite de gerações.