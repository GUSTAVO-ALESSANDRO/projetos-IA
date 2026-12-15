# Sistema Multiagentes com LangGraph

## Sobre o projeto

Este projeto implementa um sistema multiagentes para consultar cotações, pesquisar na Wikipédia, criar alertas de preço, monitorar alertas em segundo plano e enviar e-mails pelo Gmail.

Um supervisor decide qual agente especialista deve agir e os agentes especializados usam ferramentas e retornam ao supervisor até que a tarefa seja concluída.

## Arquivos esperados nesta pasta

| Arquivo | Função |
| --- | --- |
| `agente_cotacao_email.py` | Implementação principal do sistema |
| `Slide-SistemaMultiAgentes.pdf` | Slide para a apresentação da implementação e seus resultados |
| `alertas.csv` | Banco local de alertas |

## Arquitetura

O sistema possui:

* **Supervisor:** decide a próxima rota;
* **Agente de cotação:** consulta a AwesomeAPI;
* **Agente pesquisador:** consulta Wikipédia;
* **Agente de banco:** lê e grava alertas em CSV;
* **Agente notificador:** formata e envia e-mails;
* **Gatilho temporal:** verifica alertas a cada 60 segundos.

Os agentes são construídos com LangGraph e `create_react_agent`. O estado mantém as mensagens e permite que o supervisor coordene vários passos.

## Ferramentas e integrações

### AwesomeAPI

Consulta cotações em tempo real sem chave:

```text
https://economia.awesomeapi.com.br/json/last/USD-BRL

```

### Wikipédia

A biblioteca `wikipedia` permite buscar conteúdo em português.

### Gmail SMTP

O envio usa `smtplib` e `email.mime`. A conta deve usar uma senha de aplicativo do Google.

### Groq

A chave da Groq permite usar o modelo `openai/gpt-oss-20b`. A chave deve ser informada pelo terminal ou por variável de ambiente.

## Dependências

```text
langgraph
langchain
langchain-core
langchain-groq
pydantic
requests
wikipedia

```

## Criando o ambiente virtual

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install langgraph langchain langchain-core langchain-groq pydantic requests wikipedia

```

No Linux ou macOS:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install langgraph langchain langchain-core langchain-groq pydantic requests wikipedia

```

## Configuração

Ao iniciar, o programa solicita:

* chave da Groq;
* endereço Gmail remetente;
* senha de aplicativo.

Para usar o Gmail:

1. Ative a verificação em duas etapas.
2. Gere uma senha de aplicativo.
3. Use a senha de aplicativo, não a senha normal da conta.

Não salve credenciais no repositório.

## Execução

Execute a implementação principal:

```bash
python agente_cotacao_email.py

```

O programa:

* monta o grafo;
* inicia o gatilho temporal;
* solicita comandos no terminal;
* encaminha tarefas ao supervisor;
* mantém o monitoramento em segundo plano.

Para encerrar, digite:

```text
finalizar execucao

```

## Exemplos de comandos

```text
Veja a cotação atual de USD para BRL
Pesquise sobre Bitcoin na Wikipédia
Crie um alerta para USD-BRL acima de 6
Pesquise sobre a economia do Brasil e me envie por e-mail

```

## Arquivo `alertas.csv`

O CSV funciona como banco local. Cada alerta pode conter:

* identificador;
* moeda origem;
* moeda destino;
* condição;
* valor alvo;
* destinatário;
* assunto;
* status.

Quando a condição é atingida, o sistema envia o e-mail e atualiza o status para `CONCLUIDO`.

## Versões de desenvolvimento

* `teste.py`: versão com verificação de alertas e gatilho temporal.
* `teste2.py`: versão alternativa de fluxo e orquestração.
* `agente_cotacao_email.py`: versão principal usada no README do projeto.

## Principais funções

| Função | Papel |
| --- | --- |
| `cotacao_moedas()` | Consulta cotação |
| `buscar_wikipedia()` | Pesquisa conteúdo |
| `ler_banco_csv()` | Lê alertas |
| `salvar_no_csv()` | Cria alertas |
| `atualizar_status_csv()` | Atualiza status |
| `enviar_email()` | Envia mensagem |
| `analisar_alertas_pendentes()` | Verifica condições |
| `no_supervisor()` | Decide a próxima rota |
| `gatilho_temporal_background()` | Monitora a cada 60 segundos |

## Resultados esperados

O sistema demonstra:

* coordenação de agentes;
* uso de ferramentas externas;
* persistência em CSV;
* monitoramento periódico;
* envio de notificações;
* composição de várias tarefas em uma resposta.

O sucesso depende de internet, credenciais válidas e disponibilidade da Groq e da AwesomeAPI.

## Observações

* A AwesomeAPI pode mudar sua resposta ou ficar indisponível.
* A Wikipédia pode exigir acesso a internet.
* O Gmail pode bloquear acessos se a configuração estiver incorreta.
* O sistema deve ser encerrado com o comando previsto para interromper o monitoramento.
* Nunca publique chaves ou senhas no GitHub.