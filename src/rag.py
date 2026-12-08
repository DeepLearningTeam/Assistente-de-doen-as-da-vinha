"""Pipeline de conversa: visão, recuperação, resposta e citações."""
import json
import re
from dataclasses import dataclass
from typing import Annotated, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .apoio import ErroProjeto
from .config import carregar_config
from .imagem import CLASSES, Visual, analisar_cnn
from .indice import recuperar
from .modelos import ErroFormato, conversar
from .vlm import analisar_vlm, mensagem_com_foto

# A segunda frase orienta quem escreveu uma saudação ou um tema alheio; o estado continua a ser recusa.
RECUSA = ("Não encontro no corpus uma fonte que sustente uma resposta a esta pergunta. "
          "O assistente responde a perguntas de viticultura, como a poda, a proteção da vinha "
          "ou os sintomas numa folha de videira.")
PERGUNTA_FOTO = "Que sinais se veem nesta folha de videira e o que devo observar para esclarecer a hipótese?"


PROMPT_RESPOSTA = """Responde diretamente à ação pedida. Usa o histórico só para
esclarecer referências. Em 'resposta', inclui apenas os factos úteis. Cada item
tem uma frase breve e completa em 'texto' e os números das fontes em 'passagens',
ou [0] sem fontes."""


@dataclass
class Parte:
    texto: Annotated[str, Field(max_length=360)]
    # Na saída do modelo, [0] representa a resposta livre sem fontes.
    passagens: Annotated[list[int], Field(min_length=1, max_length=10)]


class GeracaoDocumental(BaseModel):
    # O esquema limita repetições que podem impedir o fecho do JSON.
    resposta: list[Parte] = Field(max_length=8)


class Resposta(BaseModel):
    # Os estados antigos continuam válidos para ler chats guardados por versões anteriores.
    estado: Literal["resposta", "recusa", "fora_tema", "social", "imagem_rejeitada", "correcao", "esclarecimento"]
    texto: str
    motivo: str = ""
    visual: Visual | None = None
    partes: list[dict] = Field(default_factory=list)
    fontes: list[dict] = Field(default_factory=list)
    consulta: str = ""
    recuperadas: list[dict] = Field(default_factory=list)
    chamadas: list[dict] = Field(default_factory=list)
    correcao: str = ""


def historico_util(turnos, limite):
    # Uma nova fotografia inicia outro caso, mesmo quando acaba rejeitada.
    for i in reversed(range(len(turnos))):
        turno = turnos[i]
        tinha_foto = turno.get("com_foto") or turno.get("foto") or turno["resposta"].get("visual")
        if turno.get("nova_foto", tinha_foto):
            turnos = turnos[i:]
            break
    # Erros de imagem e outros estados não passam a factos do diálogo.
    validos = [t for t in turnos if t["resposta"]["estado"] in {"resposta", "recusa"}]
    return validos[-limite:]


def resumo_visual(visual):
    if visual is None:
        return None
    info = {"motor": visual.motor, "descricao": visual.descricao, "estado": visual.estado}
    if visual.estado == "ok":
        info["hipotese"] = CLASSES.get(visual.classe)
    if visual.motor == "CNN":
        info["sinais_observados"] = None
        info["confianca_softmax"] = visual.confianca
        info["probabilidades"] = visual.probabilidades
    return info


def nota_visual(visual):
    hipotese = CLASSES.get(visual.classe) if visual.estado == "ok" else None
    if hipotese:
        return f"Hipótese visual: {hipotese}. A fotografia, por si só, não confirma o diagnóstico."
    return "A análise visual é inconclusiva; não permite identificar a doença com segurança."


def mensagens_resposta(config, pergunta, historico, visual, imagem, candidatos):
    mensagens = [SystemMessage(content=f"{config.prompt.strip()}\n\n{PROMPT_RESPOSTA}")]

    # Os números são locais a este turno. Os dados completos vêm do índice.
    observacao = resumo_visual(visual)
    texto = pergunta
    if historico:
        # Só as perguntas anteriores: as respostas antigas não chegam à geração como se fossem factos.
        anteriores = "\n".join(f"- {turno['pergunta'][:900]}" for turno in historico)
        texto += f"\nPerguntas anteriores da conversa, só para esclarecer referências:\n{anteriores}"
    if observacao or imagem is not None:
        texto += "\nDistingue os sinais da imagem dos sintomas gerais. Apresenta a classe como hipótese."
        if config.gerador == "llm":
            texto += " Não recebes a fotografia. A CNN fornece classe e probabilidades, sem descrição de sinais."
    if observacao:
        texto += f"\nObservação visual (hipótese): {json.dumps(observacao, ensure_ascii=False)}"
    if config.rag:
        evidencias = [
            f"[{numero}] {p['doc']}, {p['titulo']}, p. {p['pagina']}, {p['data']}, {p['contexto']}\n{p['texto']}"
            for numero, p in candidatos.items()
        ]
        texto += "\n\nPassagens de referência:\n" + "\n\n".join(evidencias)
        texto += (
            "\n\nSintetiza por palavras próprias a informação que responde diretamente ao pedido. "
            "Centra-te nos aspetos pedidos. Reúne factos repetidos e preserva as condições das fontes. "
            "Se o pedido exigir um documento, usa esse documento. Cita em 'passagens' os números "
            "que sustentam cada item. Usa os números apenas em 'passagens', sem links no texto. "
            'Se não houver evidência suficiente, devolve {"resposta":[]}.'
        )
    else:
        texto += (
            "\n\nUsa conhecimento geral. Para tratamento ou prevenção, indica medidas de maneio "
            "sem recomendar produtos ou doses sem fonte."
        )
    # A fotografia chega à geração final nos dois modos VLM.
    foto = imagem if config.gerador == "vlm" else None
    mensagens.append(mensagem_com_foto(texto, foto))
    return mensagens


CITACAO = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
ATO_NUMERADO = re.compile(
    r"\b(edital|despacho|circular)\s+(?:(?:da\s+)?dgav\s+)?"
    r"(?:n[.º°o\s]+)?(\d+)\s*/\s*(?:([a-z]{1,4})\s*/\s*)?((?:19|20)\d{2})\b",
    re.I,
)


def atos_mencionados(texto):
    """Normaliza a referência de um edital, despacho ou circular com número e ano.

    Só o estudo a usa, para descrever o conjunto de perguntas; o pipeline não decide com ela."""
    return {(tipo.casefold(), int(numero), letra.casefold(), int(ano))
            for tipo, numero, letra, ano in ATO_NUMERADO.findall(texto)}


def fonte_publica(passagem, afirmacao):
    # O chat mostra um excerto curto e o acesso à página original.
    palavras = passagem["texto"].split()
    termos = set(re.findall(r"[^\W\d_]{4,}", afirmacao.casefold()))
    tamanho = 22
    inicio = max(range(max(1, len(palavras) - tamanho + 1)), key=lambda pos: len(
        termos & set(re.findall(r"[^\W\d_]{4,}", " ".join(palavras[pos:pos + tamanho]).casefold()))
    ))
    curto = " ".join(palavras[inicio:inicio + tamanho])
    if inicio:
        curto = "…" + curto
    if inicio + tamanho < len(palavras):
        curto += "…"
    return {
        "id": passagem["id"],
        "doc": passagem["doc"], "pagina": passagem["pagina"], "data": passagem["data"],
        "titulo": passagem["titulo"], "entidade": passagem["entidade"],
        "url": passagem["url"], "contexto": passagem["contexto"], "excerto": curto,
    }


def gerar_partes(config, mensagens, candidatos, registo, etapa="geracao"):
    # Texto e fotografia partilham o mesmo esquema e orçamento de resposta.
    geracao = conversar(
        config, mensagens, GeracaoDocumental,
        limite=config.max_resposta_tokens,
        registo=registo, etapa=etapa,
    )
    if not geracao.resposta:
        return [], "geracao"
    partes = []
    for parte in geracao.resposta:
        if config.rag and re.search(r"https?://|\[D\d+\b", parte.texto, re.I):
            return [], "formato"
        texto = (CITACAO.sub("", parte.texto) if config.rag else parte.texto).strip()
        # Uma introdução sem os itens termina numa lista incompleta.
        if texto.rstrip("*_` ").endswith(":") or re.search(r"(?:^|\n)\s*(?:[-*•]|\d+[.)])\s*$", texto):
            return [], "incompleta"
        texto = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", texto).strip()
        texto = re.sub(r"\s+([.,;!?])", r"\1", texto)
        if not texto:
            return [], "formato"
        if config.rag:
            # Cada item deve permitir verificar a sua própria afirmação.
            if not any(parte.passagens):
                return [], "citacoes_ausentes"
            if any(n not in candidatos for n in parte.passagens):
                return [], "citacoes_invalidas"
        partes.append(Parte(texto, parte.passagens if config.rag else []))
    return partes, ""


def responder(pergunta, modo, historico=(), imagem=None, *, config=None, registar=False, nova_foto=True):
    """A interface e a avaliação chamam exatamente a mesma função."""
    config = config or carregar_config(modo)
    pergunta = (pergunta or "").strip()
    if not pergunta and imagem is None:
        raise ErroProjeto("Introduzir uma pergunta ou anexar uma fotografia.")
    if len(pergunta) > 2000:
        raise ErroProjeto("A pergunta pode ter até 2000 carateres.")
    pergunta = pergunta or PERGUNTA_FOTO

    chamadas = [] if registar else None
    contexto = historico_util(historico, config.historico_turnos)
    if imagem is not None and nova_foto:
        contexto = []

    visual = None
    if imagem is not None:
        visual = (analisar_vlm(config, imagem, chamadas) if config.gerador == "vlm"
                  else analisar_cnn(imagem))
        if visual.estado == "rejeitada":
            return Resposta(
                estado="imagem_rejeitada", texto=f"{visual.descricao} Enviar uma fotografia nítida de uma folha de videira.",
                motivo="imagem_fora", visual=visual, chamadas=chamadas or [],
            )

    # Sem fotografia nova, o turno continua o caso visual em curso no mesmo modo.
    observacao = visual
    if observacao is None:
        for turno in reversed(contexto):
            anterior = turno["resposta"].get("visual")
            if anterior and turno["modo"] == modo:
                observacao = Visual.model_validate(anterior)
                break

    candidatos = {}
    recuperadas = []
    consulta = ""
    if config.rag:
        # A pesquisa usa a pergunta escrita; num caso visual acrescenta-se o nome da hipótese.
        hipotese = (resumo_visual(observacao) or {}).get("hipotese")
        consulta = f"{pergunta} {hipotese}" if hipotese else pergunta
        recuperadas = recuperar(config, consulta)
        candidatos = {
            numero: p for numero, p in enumerate(recuperadas, 1)
            if not config.recusa_reforcada or p["similaridade"] >= config.limiar_reranker
        }

    def resultado(estado, texto, **dados):
        if estado == "recusa" and visual is not None:
            texto = f"{nota_visual(visual)}\n\n{texto}"
        return Resposta(
            estado=estado, texto=texto, visual=visual, consulta=consulta,
            recuperadas=recuperadas if registar else [], chamadas=chamadas or [], **dados,
        )

    if config.rag and not candidatos:
        return resultado("recusa", RECUSA, motivo="similaridade")
    try:
        mensagens = mensagens_resposta(config, pergunta, contexto, observacao, imagem, candidatos)
        partes_geradas, motivo = gerar_partes(config, mensagens, candidatos, chamadas)
        if not partes_geradas and motivo in {"incompleta", "citacoes_ausentes", "citacoes_invalidas"}:
            instrucao = "Reescreve em JSON, com uma frase completa por item. "
            if candidatos:
                ids = ", ".join(map(str, candidatos))
                instrucao += f"Cita em 'passagens' os números pertinentes entre {ids}."
            else:
                instrucao += "Em 'passagens', usa [0]."
            # A correção acrescenta contexto e mantém o sistema comum em todos os modos.
            mensagens = [*mensagens, HumanMessage(content=instrucao)]
            partes_geradas, motivo = gerar_partes(config, mensagens, candidatos, chamadas,
                                                etapa="completar_resposta")
        if not partes_geradas:
            if motivo == "incompleta":
                mensagem = "Não consegui concluir uma resposta útil a esta pergunta. Reformular a pergunta."
            elif config.rag and motivo in {"citacoes_ausentes", "citacoes_invalidas"}:
                mensagem = "Não consegui produzir uma resposta devidamente sustentada pelas fontes consultadas."
            elif motivo == "formato":
                mensagem = "Não consegui produzir uma resposta válida a esta pergunta."
            else:
                mensagem = RECUSA if config.rag else "Não tenho informação suficiente para responder com segurança."
            return resultado("recusa", mensagem, motivo=motivo)
    except ErroFormato as erro:
        if registar and config.rag:
            erro.dados.update(consulta=consulta, recuperadas=recuperadas)
        raise

    fontes = {}
    partes = []
    if visual is not None:
        partes.append({"texto": nota_visual(visual), "fontes": [], "trechos": [], "origem": "nota_visual"})
    # Reunir as citações das afirmações idênticas.
    por_texto = {}
    for parte in partes_geradas:
        por_texto.setdefault(parte.texto.strip(), []).extend(parte.passagens)
    for texto, passagens in por_texto.items():
        chaves = []
        trechos = []
        if config.rag:
            for numero in dict.fromkeys(passagens):
                passagem = candidatos[numero]
                chave = f"{passagem['doc']}:{passagem['pagina']}"
                trecho = passagem["id"]
                if trecho not in fontes:
                    fontes[trecho] = fonte_publica(passagem, texto)
                trechos.append(trecho)
                if chave not in chaves:
                    chaves.append(chave)
        partes.append({"texto": texto, "fontes": chaves, "trechos": trechos})
    return resultado(
        "resposta", "\n\n".join(p["texto"] for p in partes),
        partes=partes, fontes=list(fontes.values()),
    )
