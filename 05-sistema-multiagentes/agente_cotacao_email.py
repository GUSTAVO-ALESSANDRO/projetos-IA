# Instalações
"""
python -m pip install langgraph langchain langchain-core langchain-groq pydantic requests wikipedia
"""

# Importações
import csv
import os
from getpass import getpass
from typing import Literal
import requests
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import json
import threading
import time

import warnings
import wikipedia
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

warnings.filterwarnings("ignore")

# Constantes
INTERVALO_GATILHO = 60  # segundos entre cada verificação automática
MAX_PASSOS_POR_RODADA = 4  # máximo de agentes chamados por input ou gatilho, para evitar loops
AGENTES = ["notificador", "cotacao", "banco", "pesquisador"]
PREFIXO_EMAIL_OK = "E-mail enviado com sucesso"

# Bloqueia 2 threads mexerem no csv juntas
CSV_LOCK = threading.RLock()



# Variáveis de Ambiente e Configuração da LLM
if "GROQ_API_KEY" not in os.environ:
    os.environ["GROQ_API_KEY"] = getpass("Cole sua Groq API Key: ")

if "EMAIL_REMETENTE" not in os.environ:
    os.environ["EMAIL_REMETENTE"] = input("Digite o e-mail remetente (ex: seu_email@gmail.com): ")

if "EMAIL_SENHA" not in os.environ:
    # getpass esconde a digitação na tela para maior segurança
    os.environ["EMAIL_SENHA"] = getpass("Cole sua Senha de App do e-mail: ")

# Configurações padrão do SMTP do Gmail
os.environ.setdefault("SMTP_SERVER", "smtp.gmail.com")
os.environ.setdefault("SMTP_PORT", "465")

print("Credenciais configuradas com segurança!")

# Instância base do LLM Groq
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)




# Ferramentas do agente de cotação
@tool
def cotacao_moedas(moeda_origem: str = "USD", moeda_destino: str = "BRL") -> str:
    """
    Busca a cotação em tempo real de uma moeda de origem em relação a uma moeda de destino.
    Exemplos de código: USD (Dólar), BRL (Real), EUR (Euro), BTC (Bitcoin), GBP (Libra), etc.
    
    Os argumentos são:
        moeda_origem: Código ISO da moeda base/origem (ex: 'USD', 'EUR'). O padrão se não informado é 'USD'.
        moeda_destino: Código ISO da moeda de conversão/destino (ex: 'BRL'). O padrão se não informado é 'BRL'.
    """
    # Trata espaços ou maiúsculas extras
    origem = moeda_origem.strip().upper()
    destino = moeda_destino.strip().upper()
    
    par = f"{origem}-{destino}"
    url = f"https://economia.awesomeapi.com.br/json/last/{par}"
    
    try:
        response = requests.get(url, timeout=10)
        
        if response.status_code != 200:
            return f"Não foi possível obter a cotação para o par '{par}'. Verifique os códigos das moedas."
        
        dados = response.json()
        chave = f"{origem}{destino}"
        
        if chave in dados:
            cotacao = dados[chave]
            nome = cotacao.get("name", par)
            valor_compra = cotacao.get("bid", "N/A")
            variacao = cotacao.get("pctChange", "0")
            
            return (
                f"Cotação de {nome}:\n"
                f"- Valor atual (1 {origem}): {valor_compra} {destino}\n"
                f"- Variação no dia: {variacao}%"
            )
        else:
            return f"Par de moedas '{par}' não encontrado na API."

    except Exception as e:
        return f"Erro ao conectar com a API de cotação: {str(e)}"

@tool
def analisar_alertas_pendentes(caminho_arquivo: str = "alertas.csv") -> str:
    """
    Lê o CSV, verifica as cotações diretamente na API para cada alerta PENDENTE
    e avalia se a condição matemática foi atingida (independente da moeda).
    Apenas lê o CSV, não altera nenhum alerta.
    """
    if not os.path.exists(caminho_arquivo):
        return "Nenhum arquivo de alertas encontrado."
    
    resultados = []
    ids_atingidos = []
    cotacoes = {}
    destinatario = None
    
    try:
        with CSV_LOCK:
            with open(caminho_arquivo, mode="r", encoding="utf-8") as f:
                alertas = list(csv.DictReader(f))
            
        for alerta in alertas:
            if alerta.get("status") != "PENDENTE":
                continue
            
            origem = alerta["moeda_origem"].upper()
            destino = alerta["moeda_destino"].upper()
            preco_alvo = float(alerta["preco_alvo"])
            condicao = alerta["condicao"]
            par = f"{origem}-{destino}"
            
            # Consulta cada par de moedas só uma vez por verificação
            if par not in cotacoes:
                cotacoes[par] = None
                resp = requests.get(f"https://economia.awesomeapi.com.br/json/last/{par}", timeout=10)
                if resp.status_code == 200:
                    dados = resp.json()
                    if f"{origem}{destino}" in dados:
                        cotacoes[par] = dados[f"{origem}{destino}"]
            
            # Se não achou a cotação, tenta de novo na próxima verificação
            if cotacoes[par] is None:
                continue
            
            valor_atual = float(cotacoes[par]["bid"])
            variacao = cotacoes[par].get("pctChange", "0")
            
            atingiu = False
            if condicao == "ABAIXO_DE" and valor_atual <= preco_alvo:
                atingiu = True
            elif condicao == "ACIMA_DE" and valor_atual >= preco_alvo:
                atingiu = True
            
            if atingiu:
                email = alerta.get("email") or os.environ.get("EMAIL_REMETENTE")
                
                # Só avisa 1 destinatário por verificação, os outros ficam para a próxima
                if destinatario is None:
                    destinatario = email
                if email == destinatario:
                    resultados.append(
                        f"- ID {alerta['id']}: {origem}/{destino} chegou a {valor_atual} {destino} "
                        f"(Alvo: {condicao} {preco_alvo}) | Variação no dia: {variacao}%"
                    )
                    ids_atingidos.append(str(alerta["id"]))
        
        if not resultados:
            return "Nenhum alerta pendente atingiu a condição no momento. Nenhuma ação é necessária."
        
        resumo = "\n".join(resultados)
        ids_texto = ", ".join(ids_atingidos)
        
        return (
            f"ALERTAS ATINGIDOS (destinatário do e-mail: {destinatario}):\n{resumo}\n\n"
            f"IDS ATINGIDOS: {ids_texto}"
        )
    except Exception as e:
        return f"Erro ao analisar alertas pendentes: {str(e)}"


# Ferramentas do agente notificador
@tool
def enviar_email(assunto: str, corpo: str, destinatario: str = None) -> str:
    """
    Formata e envia um e-mail profissional via SMTP.
    Use quando o usuário ou outro agente solicitar o envio de alertas, notificações ou relatórios.
    Use esse padrão colocando as mesmas palavras e só trocando onde tem uma instrução entre colchetes "[INSTRUÇÃO]"

    Args:
        assunto: Título sucinto do alerta (ex: 'Alerta de Cotação: [Tema em 5 a 8 palavras]', 'Tema relacionado em 10 palavras em média').
        corpo: O texto do e-mail preenchido seguindo o TEMPLATE PADRÃO:
        
        [TEMPLATE PADRÃO PARA O CORPO]:
        Prezado(a) [Nome ou Cliente],

        Espero que esteja bem.
        [INTRODUÇÃO / MOTIVO DO CONTATO - Ex: Gostaria de informar que identificamos uma oscilação relevante...]
        [DETALHAMENTO DOS DADOS - Ex: A moeda atingiu a marca de R$ X,XX, representando uma variação de Y%...]
        [RECOMENDAÇÃO / PRÓXIMOS PASSOS - Ex: Recomendamos a revisão do orçamento...]

        Atenciosamente,
        [Nome do remetente / Sistema de Alertas]
        destinatario: O e-mail de destino (ex: 'usuario@empresa.com'). Se não foi informado, OMITA este campo.
    """
    remetente = os.environ.get("EMAIL_REMETENTE")
    senha = os.environ.get("EMAIL_SENHA")
    servidor_smtp = os.environ.get("SMTP_SERVER", "smtp.gmail.com")
    # Forçar porta 465 com SSL direto ou 587 com STARTTLS de forma consistente
    porta_smtp = int(os.environ.get("SMTP_PORT", 465))

    if not remetente or not senha:
        return "Erro: As credenciais de e-mail (EMAIL_REMETENTE ou EMAIL_SENHA) não foram configuradas."

    # Se o destinatário não for informado, envia para o e-mail cadastrado nas variáveis de ambiente
    if not destinatario or destinatario.strip().lower() in ("none", "null"):
        destinatario = remetente

    try:
        mensagem = MIMEMultipart()
        mensagem["From"] = remetente
        mensagem["To"] = destinatario
        mensagem["Subject"] = assunto
        mensagem.attach(MIMEText(corpo, "plain", "utf-8"))

        import ssl
        contexto = ssl.create_default_context()

        if porta_smtp == 465:
            # Conexão SSL direta na porta 465
            with smtplib.SMTP_SSL(servidor_smtp, porta_smtp, context=contexto, timeout=15) as servidor:
                servidor.login(remetente, senha)
                servidor.send_message(mensagem)
        else:
            # Conexão STARTTLS na porta 587
            with smtplib.SMTP(servidor_smtp, porta_smtp, local_hostname="localhost", timeout=15) as servidor:
                servidor.ehlo("localhost")
                servidor.starttls(context=contexto)
                servidor.ehlo("localhost")
                servidor.login(remetente, senha)
                servidor.send_message(mensagem)

        # IMPRESSÃO DOS DETALHES DO E-MAIL
        print("\n" + "=" * 50)
        print("[E-MAIL ENVIADO COM SUCESSO]")
        print(f" De (Origem) : {remetente}")
        print(f" Para (Destino): {destinatario}")
        print(f" Assunto      : {assunto}")
        print(f" Corpo:\n{corpo}")
        print("=" * 50 + "\n")

        return f"{PREFIXO_EMAIL_OK} para {destinatario} com o assunto: '{assunto}'."

    except Exception as e:
        return f"Erro ao enviar e-mail: {str(e)}"

# Ferramentas do agente pesquisador
@tool
def buscar_wikipedia(query: str) -> str:
    """Busca informações sobre um tema na Wikipedia em português.
    Use quando um usuário ou agente perguntar sobre fatos, pessoas, lugares, eventos, conceitos ou moedas.
    """
    try:
        wikipedia.set_lang("pt")
        try:
            return wikipedia.summary(query, sentences=4)
        except wikipedia.exceptions.DisambiguationError as e:
            return wikipedia.summary(e.options[0], sentences=4)
    except Exception:
        return f"Não encontrei informações sobre '{query}' na Wikipedia."

# Ferramentas do agente de banco
@tool
def ler_banco_csv(caminho_arquivo: str = "alertas.csv") -> str:
    """
    Lê os registros de alertas do banco de dados CSV.
    Colunas do CSV: id, email, moeda_origem, moeda_destino, preco_alvo, condicao, status
    """
    if not os.path.exists(caminho_arquivo):
        return f"O arquivo '{caminho_arquivo}' não existe."
    
    try:
        dados = []
        with CSV_LOCK:
            with open(caminho_arquivo, mode="r", encoding="utf-8") as f:
                leitor = csv.DictReader(f)
                for linha in leitor:
                    dados.append(dict(linha))
                
        if not dados:
            return f"O arquivo '{caminho_arquivo}' está vazio."
        
        return json.dumps(dados, ensure_ascii=False, indent=2)
    except Exception as e:
        return f"Erro ao ler o arquivo CSV: {str(e)}"

@tool
def salvar_no_csv(
    preco_alvo: str,
    moeda_origem: str = "USD",
    moeda_destino: str = "BRL",
    condicao: str = "ACIMA_DE",
    email: str = None,
    status: str = "PENDENTE",
    caminho_arquivo: str = "alertas.csv"
) -> str:
    """
    Salva um novo alerta de cotação no arquivo CSV.
    
    Args:
        preco_alvo: Valor limite de preço para disparo, com ponto decimal (ex: '5.80'). Obrigatório.
        moeda_origem: Código ISO da moeda de origem (padrão 'USD').
        moeda_destino: Código ISO da moeda de destino (padrão 'BRL').
        condicao: 'ACIMA_DE' (padrão) ou 'ABAIXO_DE'.
        email: E-mail do usuário que receberá o alerta. Se o usuário não informou, omita este campo.
        status: Status inicial do alerta (padrão 'PENDENTE').
        caminho_arquivo: O caminho do arquivo CSV (padrão 'alertas.csv').
    """
    # Se o e-mail não for informado, usa o e-mail cadastrado nas variáveis de ambiente
    if not email or email.strip().lower() in ("none", "null"):
        email = os.environ.get("EMAIL_REMETENTE")
    
    # Valida o preço e a condição para o alerta nunca ficar quebrado no CSV
    try:
        preco_alvo = float(str(preco_alvo).replace(",", "."))
    except ValueError:
        return f"Erro: preço alvo inválido ('{preco_alvo}'). Informe um número, ex: 5.80"
    
    condicao = condicao.strip().upper().replace(" ", "_")
    if condicao not in ("ACIMA_DE", "ABAIXO_DE"):
        return "Erro: 'condicao' deve ser 'ACIMA_DE' ou 'ABAIXO_DE'."
        
    try:
        with CSV_LOCK:
            existe = os.path.exists(caminho_arquivo)
            
            # Gerar o próximo ID de forma automática
            proximo_id = 1
            if existe:
                with open(caminho_arquivo, mode="r", encoding="utf-8") as f:
                    leitor = list(csv.DictReader(f))
                    if leitor:
                        try:
                            proximo_id = int(leitor[-1].get("id", 0)) + 1
                        except ValueError:
                            proximo_id = len(leitor) + 1

            campos = ["id", "email", "moeda_origem", "moeda_destino", "preco_alvo", "condicao", "status"]
            
            with open(caminho_arquivo, mode="a", newline="", encoding="utf-8") as f:
                escritor = csv.DictWriter(f, fieldnames=campos)
                if not existe or os.stat(caminho_arquivo).st_size == 0:
                    escritor.writeheader()
                    
                escritor.writerow({
                    "id": proximo_id,
                    "email": email,
                    "moeda_origem": moeda_origem.strip().upper(),
                    "moeda_destino": moeda_destino.strip().upper(),
                    "preco_alvo": preco_alvo,
                    "condicao": condicao,
                    "status": status.upper()
                })
            
        return f"Alerta #{proximo_id} registrado com sucesso no CSV para '{email}'."
    except Exception as e:
        return f"Erro ao salvar no CSV: {str(e)}"

@tool
def atualizar_status_csv(alerta_ids: str, novo_status: str = "CONCLUIDO", caminho_arquivo: str = "alertas.csv") -> str:
    """
    Atualiza o status de um ou mais alertas pelo ID no arquivo CSV.
    Use esta ferramenta após enviar o e-mail de notificação para marcar os alertas como CONCLUIDO.
    
    Args:
        alerta_ids: Os IDs dos alertas a alterar, separados por vírgula (ex: '1' ou '1,2,3').
        novo_status: O novo status (padrão 'CONCLUIDO').
        caminho_arquivo: Caminho do arquivo CSV (padrão 'alertas.csv').
    """
    if not os.path.exists(caminho_arquivo):
        return f"O arquivo '{caminho_arquivo}' não existe."
    
    try:
        ids = str(alerta_ids).replace(" ", "").split(",")
        linhas = []
        alterados = 0
        
        with CSV_LOCK:
            with open(caminho_arquivo, mode="r", encoding="utf-8") as f:
                leitor = csv.DictReader(f)
                campos = leitor.fieldnames
                for linha in leitor:
                    if linha.get("id") in ids:
                        linha["status"] = novo_status.upper()
                        alterados += 1
                    linhas.append(linha)
                    
            if alterados == 0:
                return f"Nenhum alerta com os IDs '{alerta_ids}' foi encontrado no CSV."
                
            with open(caminho_arquivo, mode="w", newline="", encoding="utf-8") as f:
                escritor = csv.DictWriter(f, fieldnames=campos)
                escritor.writeheader()
                escritor.writerows(linhas)
            
        return f"{alterados} alerta(s) atualizado(s) com sucesso para '{novo_status.upper()}' (IDs: {alerta_ids})."
    except Exception as e:
        return f"Erro ao atualizar o status no CSV: {str(e)}"




# Estado do Grafo, ou seja, qual nó está ativo
class EstadoEquipe(MessagesState):
    proximo: str  # Nome do nó para onde o fluxo vai a seguir
    email_enviado: bool  # True se o notificador já enviou e-mail nesta rodada
    alertas_atingidos: str  # Resultado da análise de alertas feita pelo agente de cotação

# Schema de decisão do Supervisor, via Pydantic
class Rota(BaseModel):
    proximo: Literal["notificador", "cotacao", "pesquisador", "banco", "FIM"] = Field(
        description=(
            "Indica o próximo agente a agir na conversa:\n" \
            "- 'cotacao': Para buscar cotação, taxas e valores de moedas em tempo real.\n" \
            "- 'pesquisador': Para pesquisar conceitos/fatos na Wikipedia.\n" \
            "- 'banco': Para cadastrar/consultar/cancelar alertas no CSV.\n" \
            "- 'notificador': Para enviar e-mails (somente se o usuário pedir o envio de um e-mail).\n" \
            "- 'FIM': Escolha isto SEMPRE que um agente já tiver gerado uma resposta para o usuário " \
            "ou quando o agente fizer uma pergunta aguardando resposta do usuário."
        )
    )




# Agentes ReAct
agente_notificador = create_react_agent(
    model=llm,
    tools=[enviar_email],
    prompt=(
        "Você é o especialista em Notificações. Sua função é formatar e enviar e-mails de alerta ou relatórios.\n"
        "REGRAS:\n"
        "1. Execute a ferramenta 'enviar_email' apenas UMA vez por solicitação, reunindo TODAS as informações em um único e-mail.\n"
        "2. Use somente os dados fornecidos, sem inventar valores. Se o agente cotacao enviou 'ALERTAS ATINGIDOS', "
        "envie o e-mail avisando TODOS eles e use o destinatário informado. Se nenhum destinatário foi informado, omita o campo 'destinatario'.\n"
        "3. Se a ferramenta retornar erro de conexão, não tente chamá-la novamente na mesma rodada; apenas informe o erro.\n"
        "4. Você SÓ tem a ferramenta 'enviar_email'. Depois de enviar, apenas confirme em uma frase. "
        "NUNCA tente atualizar o CSV ou marcar alertas, isso é função do agente banco."
    )
)

agente_banco = create_react_agent(
    model=llm,
    tools=[ler_banco_csv, salvar_no_csv, atualizar_status_csv],
    prompt=(
        "Você é o responsável pelo Banco de Dados de Alertas. Sua função é cadastrar novos alertas de cotação e consultar o CSV.\n"
        "REGRAS:\n"
        "1. Para criar um alerta use 'salvar_no_csv'. Valores padrão: moeda_origem='USD', moeda_destino='BRL', "
        "condicao='ACIMA_DE' (use 'ABAIXO_DE' se o usuário falar em cair, baixar ou ficar abaixo). "
        "Só o preço alvo é obrigatório, NUNCA pergunte por dados que têm valor padrão.\n"
        "2. Caso o usuário NÃO informe um e-mail, NÃO PERGUNTE o e-mail a ele! "
        "Deixe o campo 'email' omisso ao chamar a ferramenta 'salvar_no_csv' (ela usará o e-mail padrão do sistema automaticamente).\n"
        "3. NUNCA execute 'atualizar_status_csv' para marcar um alerta como CONCLUIDO logo após criá-lo!\n"
        "4. Se a mensagem for do [SISTEMA] (verificação automática) e o agente notificador já confirmou o envio do e-mail, "
        "chame 'atualizar_status_csv' UMA vez, passando em 'alerta_ids' um TEXTO com os IDs da linha 'IDS ATINGIDOS' "
        "enviada pelo agente cotacao (ex: '2,3,6'), nunca uma lista.\n"
        "5. Use ponto como separador decimal no preço alvo (ex: 5.80)."
    )
)

agente_cotacao = create_react_agent(
    model=llm,
    tools=[cotacao_moedas, analisar_alertas_pendentes],
    prompt=(
        "Você é o especialista em Cotações de Moedas. Sua função é buscar informações sobre câmbio e valores monetários entre 2 moedas.\n"
        "REGRAS:\n"
        "1. Se o usuário pedir mais de uma cotação, consulte todas antes de responder.\n"
        "2. Quando for solicitado para VERIFICAR ALERTAS PENDENTES, use obrigatoriamente a ferramenta "
        "'analisar_alertas_pendentes', chame ela apenas UMA vez e repasse o resultado sem alterar."
    )
)

agente_pesquisador = create_react_agent(
    model=llm,
    tools=[buscar_wikipedia],
    prompt="Você é o especialista em Pesquisa. Busca dados no Wikipedia e retorna a informação resumida, mas completa para o usuário"
)




# Nós Agentes do Grafo

# Função genérica para criar agentes
def criar_no_agente(nome_agente: str, agente_react):
    def no(state: EstadoEquipe):
        print(f"\n[Nó Ativo]: {nome_agente.upper()}")
        # Manda só as últimas mensagens para economizar tokens
        resultado = agente_react.invoke({"messages": state["messages"][-8:]})
        
        atualizacao = {}
        texto_alertas = ""
        
        # Inspeciona as mensagens para identificar chamadas de ferramenta
        for msg in resultado.get("messages", []):
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"[Ferramenta Chamada pelo {nome_agente.upper()}]: {tc.get('name')} | Argumentos: {tc.get('args')}")
            elif getattr(msg, "type", "") == "tool":
                print(f"[Retorno da Ferramenta ({getattr(msg, 'name', 'tool')})]: {msg.content}")
                conteudo = str(msg.content)
                
                # Confirma pelo retorno da ferramenta que o e-mail foi mesmo enviado
                if getattr(msg, "name", "") == "enviar_email" and conteudo.startswith(PREFIXO_EMAIL_OK):
                    atualizacao["email_enviado"] = True
                
                # Guarda o resultado da análise quando algum alerta foi atingido
                if getattr(msg, "name", "") == "analisar_alertas_pendentes" and conteudo.startswith("ALERTAS ATINGIDOS"):
                    texto_alertas = conteudo

        ultima_msg = resultado["messages"][-1]
        
        # Passa o resultado da ferramenta exatamente como veio, para a LLM não resumir os dados
        if texto_alertas:
            msg_resposta = ultima_msg.copy(update={"name": nome_agente, "content": texto_alertas})
            atualizacao["alertas_atingidos"] = texto_alertas
        else:
            msg_resposta = ultima_msg.copy(update={"name": nome_agente})
        
        atualizacao["messages"] = [msg_resposta]
        return atualizacao
    return no

# Criação dos agentes
no_notificador = criar_no_agente("notificador", agente_notificador)
no_banco = criar_no_agente("banco", agente_banco)
no_cotacao = criar_no_agente("cotacao", agente_cotacao)
no_pesquisador = criar_no_agente("pesquisador", agente_pesquisador)

# Nó Supervisor
def no_supervisor(state: EstadoEquipe):
    ultimo_agente = None
    passos = 0
    texto_humano = ""
    
    # Olha só a rodada atual, para na última mensagem do usuário ou do sistema
    for msg in reversed(state["messages"]):
        if getattr(msg, "type", "") == "human":
            texto_humano = str(msg.content)
            break
        nome = getattr(msg, "name", None)
        if nome in AGENTES:
            passos += 1
            if ultimo_agente is None:
                ultimo_agente = nome

    # Gatilho de 60s: fluxo fixo cotacao -> notificador -> banco, sem a LLM decidir a rota
    if texto_humano.startswith("[SISTEMA]"):
        if passos == 0:
            proximo_no = "cotacao"
        elif ultimo_agente == "cotacao" and state.get("alertas_atingidos"):
            proximo_no = "notificador"
        elif ultimo_agente == "notificador" and state.get("email_enviado"):
            proximo_no = "banco"
        else:
            proximo_no = "FIM"

    # Mensagem do usuário: a LLM decide a rota, mas com as travas
    else:
        instrucao = (
            "Você é o supervisor encarregado de gerenciar a conversa entre os agentes: "
            "'notificador', 'cotacao', 'banco', 'pesquisador'.\n\n"
            "REGRAS DE ROTEAMENTO:\n"
            "1. Analise o pedido do usuário e o que os agentes já responderam nesta rodada.\n"
            "2. Se a tarefa solicitada foi CONCLUÍDA ou se o agente já respondeu/gerou o resultado, escolha 'FIM'.\n"
            "3. Se ainda houver pendências (ex: cotação a buscar, pesquisa na Wikipedia ou alerta para salvar), "
            "direcione para o agente responsável.\n"
            "4. Só use 'notificador' se o usuário pedir explicitamente o ENVIO de um e-mail. Criar um alerta NÃO exige "
            "e-mail agora, pois o sistema verifica os alertas sozinho a cada 60 segundos e avisa por e-mail."
        )

        if passos >= MAX_PASSOS_POR_RODADA:
            print(f"\n[Supervisor Guardrail]: Limite de {MAX_PASSOS_POR_RODADA} agentes por rodada. Forçando 'FIM'.")
            proximo_no = "FIM"
        else:
            try:
                llm_estruturado = llm.with_structured_output(Rota)
                # Passa apenas as mensagens recentes para economizar cota de tokens do modelo
                mensagens_recentes = state["messages"][-10:]
                decisao = llm_estruturado.invoke([("system", instrucao)] + mensagens_recentes)
                proximo_no = decisao.proximo
            except Exception as e:
                # Mostra o erro (ex: limite de tokens da Groq) em vez de esconder
                print(f"\n[Supervisor] Erro ao decidir a rota: {e}")
                proximo_no = "FIM"

            # Trava do notificador, só permite 1 envio por input
            if proximo_no == "notificador" and (state.get("email_enviado") or ultimo_agente == "notificador"):
                print("\n[Supervisor Guardrail]: Bloqueou envio duplicado de e-mail. Forçando 'FIM'.")
                proximo_no = "FIM"

            # Trava geral de repetição, não chama o mesmo agente 2 vezes seguidas
            elif proximo_no != "FIM" and proximo_no == ultimo_agente:
                print(f"\n[Supervisor Guardrail]: Bloqueou repetição do agente '{proximo_no}'. Forçando 'FIM'.")
                proximo_no = "FIM"

    print(f"\n[Supervisor Decisão]: Próximo nó -> '{proximo_no}'")
    return {"proximo": proximo_no}

# Montagem do Grafo Multiagente
builder = StateGraph(EstadoEquipe)

# Adiciona Nós
builder.add_node("supervisor", no_supervisor)
builder.add_node("notificador", no_notificador)
builder.add_node("cotacao", no_cotacao)
builder.add_node("banco", no_banco)
builder.add_node("pesquisador", no_pesquisador)

# Entrada Principal
builder.add_edge(START, "supervisor")

# Aresta Condicional
builder.add_conditional_edges(
    "supervisor",
    lambda state: state["proximo"],
    {
        "notificador": "notificador",
        "cotacao": "cotacao",
        "banco": "banco",
        "pesquisador": "pesquisador",
        "FIM": END
    }
)

# Arestas de Retorno ao Supervisor
builder.add_edge("notificador", "supervisor")
builder.add_edge("cotacao", "supervisor")
builder.add_edge("banco", "supervisor")
builder.add_edge("pesquisador", "supervisor")

# Instância do gerenciador de memória em RAM
memoria = MemorySaver()

# Compilação do Grafo com memória
app = builder.compile(checkpointer=memoria)

# Função que exibe o grafo
def exibir_grafo(app_compilado):
    print("\n--- Estrutura em Grafo (Mermaid) ---")
    print(app_compilado.get_graph().draw_mermaid())
    print("------------------------------------\n")


# Função que apenas acorda os agentes a cada 60 segundos
def gatilho_temporal_background(app_compilado):
    """
    Despertador externo a cada 60s. Envia um input de sistema para o grafo e
    os agentes (cotação, notificador e banco) fazem toda a verificação dos alertas.
    """
    while True:
        time.sleep(INTERVALO_GATILHO)
        try:
            # Thread nova a cada verificação, assim uma rodada não mistura mensagens da outra
            config = {"configurable": {"thread_id": f"timer_{int(time.time())}"}}

            app_compilado.invoke(
                {
                    "messages": [
                        HumanMessage(
                            content="[SISTEMA]: Verifique os alertas pendentes agora (verificação automática). "
                                    "Cada agente executa SOMENTE a sua própria função."
                        )
                    ],
                    "email_enviado": False,
                    "alertas_atingidos": ""
                },
                config=config
            )
        except Exception as e:
            print(f"\n[Timer Background] Erro ao disparar verificação: {e}")



# Execução Principal
if __name__ == "__main__":
    exibir_grafo(app)

    thread_timer = threading.Thread(
        target=gatilho_temporal_background, 
        args=(app,), 
        daemon=True
    )
    thread_timer.start()
    print(f"[INFORMAÇÃO] Despertador de monitoramento iniciado (dispara a cada {INTERVALO_GATILHO}s).")

    configuracao_sessao = {"configurable": {"thread_id": "sessao_usuario_1"}}

    while True:
        entrada_usuario = input("\nVocê: ").strip()
        if not entrada_usuario:
            continue
        if entrada_usuario.lower() == "finalizar execucao":
            break
            
        # Após um input o e-mail é liberado de novo
        estado_inicial = {
            "messages": [HumanMessage(content=entrada_usuario)],
            "email_enviado": False,
            "alertas_atingidos": ""
        }
        
        try:
            mensagens_impressas = len(app.get_state(configuracao_sessao).values.get("messages", []))

            # printa as mensagens dos agnetes
            for evento in app.stream(estado_inicial, config=configuracao_sessao, stream_mode="values"):
                mensagens = evento.get("messages", [])
                while mensagens_impressas < len(mensagens):
                    msg = mensagens[mensagens_impressas]
                    if getattr(msg, "content", None) and getattr(msg, "type", "") != "human":
                        nome_agente = getattr(msg, "name", "Assistente")
                        print(f"\n[{nome_agente}]: {msg.content}")
                    mensagens_impressas += 1
        except Exception as e:
            print(f"\n[Erro] Não foi possível concluir esta rodada: {e}")
