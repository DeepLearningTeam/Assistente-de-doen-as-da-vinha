"""Preparar anotação humana e produzir os CSV de resultados a partir dos JSON."""
import argparse
import csv
import hashlib
import io
import json
import random
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from src.apoio import ErroProjeto, RAIZ, escrever_atomico, gravar_json, ler_json, sha256
from src.imagem import CLASSES

from . import FICHEIRO_SPLITS, PASTA_ANOTACOES, PASTA_DADOS
from .avaliar import caminho_execucao
from .preparar_cnn import SEED_MODELO

FONTES = PASTA_DADOS / "perguntas/passagens_fonte.csv"
COLUNAS_FONTES = (
    "id_pergunta", "split", "pergunta", "criterio_evidencia", "doc_id", "pagina_pdf",
    "passagem_id", "passagem_sha256", "texto_passagem", "evidencia",
)
COLUNAS_ANOTACAO = (
    "id_afirmacao", "chave_resposta", "id_pergunta", "condicao", "temperatura", "repeticao",
    "pergunta", "afirmacao", "fonte_citada", "trechos_no_json", "resposta_ref",
    "suportada", "correta_face_referencia", "resposta_correta", "tipo_erro", "anotador",
    "classe_resposta", "imagem_sha256", "pedido_identificacao", "origem_sha256",
)
FOLHAS_ANOTACAO = ("anotador_1.csv", "anotador_2.csv", "consenso.csv")
COLUNAS_RESULTADOS = (
    "execucao", "split", "via", "modelo", "config", "seed", "repeticao",
    "id_pergunta_ou_imagem", "temperatura", "metrica", "valor", "data", "commit",
)
COLUNAS_TABELA = (
    "execucao", "split", "condicao", "modelo", "seed", "temperatura", "metrica",
    "valor", "ic95_inf", "ic95_sup", "n_unidades", "unidade",
)
COLUNAS_CONFUSAO = ("execucao", "split", "condicao", "modelo", "seed", "classe_real", "saida", "n")
METRICAS_PROBABILISTICAS = ("log_loss", "roc_auc_ovr_macro")
VALIDAS = {"S", "N", "parcial"}
SPLIT_DESCONHECIDO = "fotografia_sem_split_declarado"


def csv_gravar(caminho, colunas, linhas):
    buffer = io.StringIO(newline="")
    escritor = csv.DictWriter(buffer, fieldnames=colunas)
    escritor.writeheader()
    escritor.writerows(linhas)
    escrever_atomico(caminho, lambda f: f.write(buffer.getvalue().encode("utf-8-sig")))


def csv_ler(caminho):
    if not caminho.is_file():
        return []
    with caminho.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def carregar(nome):
    pasta = caminho_execucao(nome)
    if not (pasta / "execucao.json").is_file():
        raise ErroProjeto(f"Não existe a execução {nome}.")
    manifesto = ler_json(pasta / "execucao.json")
    itens = [ler_json(p) for p in sorted((pasta / "itens").glob("*.json"))]
    if not itens:
        raise ErroProjeto(f"A execução {nome} não tem itens guardados.")
    esperado = manifesto["parametros"]["itens_previstos"]
    if manifesto["parametros"]["tipo"] == "conversa_imagem" and len(itens) != esperado:
        raise ErroProjeto(f"{nome}: retomar o ensaio de conversas antes de anotar ou resumir ({len(itens)}/{esperado}).")
    if len(itens) < esperado:
        print(f"{nome}: execução parcial ({len(itens)}/{esperado} itens).")
    return manifesto, itens


def tem_nota_visual(item):
    partes = item.get("partes", [])
    if not partes:
        return False
    primeira = partes[0]
    if primeira.get("origem") == "nota_visual":
        return True
    # Reconhecer o texto da nota no primeiro parágrafo das execuções anteriores.
    visual = item.get("visual")
    if not visual or primeira.get("fontes"):
        return False
    hipotese = CLASSES.get(visual.get("classe")) if visual.get("estado") == "ok" else None
    nota = (f"Hipótese visual: {hipotese}. A fotografia, por si só, não confirma o diagnóstico."
            if hipotese else "A análise visual é inconclusiva; não permite identificar a doença com segurança.")
    return primeira["texto"] == nota


def partes_anotaveis(item, tipo):
    if item["estado"] != "resposta" and tipo == "texto":
        return
    partes = item.get("partes", [])
    omitir_nota = tipo == "resposta_imagem" and tem_nota_visual(item)
    if tipo == "resposta_imagem" and not partes:
        # A marcação do pedido também abrange recusas e falhas sem afirmações.
        partes = [{"texto": item.get("texto", item.get("erro", "")), "fontes": [], "trechos": []}]
    for numero, parte in enumerate(partes, 1):
        if numero != 1 or not omitir_nota:
            yield numero, parte


def assinatura_json(dados):
    return hashlib.sha256(json.dumps(dados, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def id_afirmacao_base(chave, identificador):
    # Uma divisão manual pode acrescentar um sufixo ao ID exportado.
    base = re.match(rf"{re.escape(chave)}:\d+", identificador)
    return base.group() if base else None


def filtrar_anotacoes(linhas, itens, tipo, nome):
    originais = {f"{item['chave']}:{numero}": (item, numero, parte) for item in itens
                 for numero, parte in partes_anotaveis(item, tipo)}
    validas = {}
    for linha in linhas:
        identificador = linha.get("id_afirmacao") or ""
        chave = linha.get("chave_resposta") or ""
        base = id_afirmacao_base(chave, identificador)
        original = originais.get(base)
        if original is None:
            continue
        item, numero, parte = original
        if tipo == "texto":
            try:
                temperatura = float(linha.get("temperatura") or "")
            except ValueError:
                continue
            if (linha.get("id_pergunta"), linha.get("condicao"), temperatura) != (
                item["referencia"]["id"], item["modo"], item["temperatura"],
            ):
                continue
        if tipo == "resposta_imagem" and linha.get("imagem_sha256") not in {None, "", item.get("imagem_sha256")}:
            continue
        assinatura = linha.get("origem_sha256")
        if assinatura:
            if assinatura != assinatura_json([nome, item, numero]):
                continue
        else:
            if tipo == "resposta_imagem" and (
                not item.get("imagem_sha256") or linha.get("imagem_sha256") != item["imagem_sha256"]
                or not item.get("pergunta") or linha.get("pergunta") != item["pergunta"]
            ):
                continue
            # Nas folhas antigas, verificar também o texto e as fontes exportados.
            afirmacao = " ".join((linha.get("afirmacao") or "").split())
            texto = " ".join(parte["texto"].split())
            excerto = identificador != base and afirmacao and afirmacao in texto
            if afirmacao != texto and not excerto:
                continue
            if any((linha.get(campo) or "") != " | ".join(parte.get(campo_parte, []))
                   for campo, campo_parte in (("fonte_citada", "fontes"), ("trechos_no_json", "trechos"))):
                continue
        if identificador in validas and validas[identificador] != linha:
            raise ErroProjeto(f"{identificador}: ID de afirmação repetido com dados diferentes.")
        validas[identificador] = linha
    return list(validas.values())


def preparar_anotacao(nome, destino=PASTA_ANOTACOES):
    manifesto, itens = carregar(nome)
    tipo = manifesto["parametros"]["tipo"]
    conversa = tipo == "conversa_imagem"
    if conversa:
        tipo = "resposta_imagem"
    if tipo not in {"texto", "resposta_imagem"}:
        raise ErroProjeto("A anotação de afirmações exige uma execução de respostas.")
    linhas = []
    for item in itens:
        for ordem, (numero, parte) in enumerate(partes_anotaveis(item, tipo)):
            ref = item.get("referencia") or {
                "id": item["imagem_sha256"], "pergunta": item["pergunta"], "resposta_ref": "",
            }
            linhas.append({
                "id_afirmacao": f"{item['chave']}:{numero}", "chave_resposta": item["chave"],
                "id_pergunta": f"{item['id_caso']}-T{item['turno']}" if conversa else ref["id"],
                "condicao": item["modo"], "temperatura": item.get("temperatura", 0),
                "repeticao": item.get("repeticao", 1), "pergunta": ref["pergunta"], "afirmacao": parte["texto"],
                "fonte_citada": " | ".join(parte["fontes"]), "trechos_no_json": " | ".join(parte["trechos"]),
                "resposta_ref": ref["resposta_ref"], "imagem_sha256": item.get("imagem_sha256", ""),
                "pedido_identificacao": ("S" if item["turno"] == 1 else "N") if conversa and ordem == 0 else "",
                "origem_sha256": assinatura_json([nome, item, numero]),
            })
    pasta = destino / nome
    for nome_csv in FOLHAS_ANOTACAO:
        caminho = pasta / nome_csv
        if caminho.exists():
            print(f"Já existe: {caminho}")
        else:
            csv_gravar(caminho, COLUNAS_ANOTACAO, linhas)
    print(f"{len(linhas)} linhas a rever em {pasta}.")


def taxa(grupos):
    numerador = sum(v[0] for v in grupos)
    denominador = sum(v[1] for v in grupos)
    return numerador / denominador if denominador else None


def agrupar(linhas, chave):
    grupos = defaultdict(list)
    for linha in linhas:
        grupos[chave(linha)].append(linha)
    return grupos


def intervalo(amostra, calcular, repeticoes):
    """Reamostra unidades completas para conservar a dependência entre repetições."""
    n = len(amostra)
    if n < 2:
        return None, None
    rng = random.Random(42)
    valores = []
    for _ in range(repeticoes):
        valor = calcular(rng.choices(amostra, k=n))
        if valor is not None:
            valores.append(valor)
    if not valores:
        return None, None
    return tuple(map(float, np.percentile(valores, [2.5, 97.5])))


def linha_tabela(base, metrica, valor, n, unidade, limites=(None, None)):
    return {
        **base, "metrica": metrica, "valor": valor, "n_unidades": n, "unidade": unidade,
        "ic95_inf": limites[0], "ic95_sup": limites[1],
    }


def posicao_fonte(passagens, doc_id, paginas=None, tolerancia=0):
    """Posição e score da primeira correspondência de documento e, opcionalmente, página."""
    for posicao, passagem in enumerate(passagens, 1):
        if passagem.get("doc", passagem.get("doc_id")) != doc_id:
            continue
        if paginas is None or any(abs(passagem["pagina"] - pagina) <= tolerancia for pagina in paginas):
            return posicao, passagem.get("score", passagem.get("similaridade"))
    return None, None


def estado_pesquisa(item):
    if (item.get("motivo") == "documento_ausente" or
            item.get("estado") in {"fora_tema", "esclarecimento", "social", "correcao", "imagem_rejeitada"} or
            item.get("etapa_erro") in {"ambito", "analise_visual"}):
        return "omitida"
    return "registada" if isinstance(item.get("recuperadas"), list) else "desconhecida"


def atingiu_pagina(item):
    if estado_pesquisa(item) != "registada":
        return None
    ref = item["referencia"]
    passagens = item["recuperadas"][:item["top_k"]]
    return posicao_fonte(passagens, ref["doc_id"], {int(ref["pagina_pdf"])})[0] is not None


def hash_passagem(texto):
    """Ignora apenas diferenças de espaços e quebras de linha; não aproxima o significado."""
    return hashlib.sha256(" ".join(texto.split()).encode("utf-8")).hexdigest()


def carregar_fontes(caminho=FONTES):
    fontes = defaultdict(list)
    for linha in csv_ler(caminho):
        evidencia = " ".join(linha["evidencia"].split())
        estado = linha.get("estado_validacao", "validada" if evidencia else "")
        if estado != "validada":
            continue
        texto = linha["texto_passagem"]
        if (not evidencia or evidencia not in " ".join(texto.split()) or
                hash_passagem(texto) != linha["passagem_sha256"]):
            raise ErroProjeto(f"{linha['id_pergunta']}: referência validada sem evidência literal ou hash coerente.")
        if not linha["doc_id"].strip() or int(linha["pagina_pdf"]) < 1:
            raise ErroProjeto(f"{linha['id_pergunta']}: documento/página da passagem inválidos.")
        fontes[(linha["id_pergunta"], linha["pergunta"], linha["criterio_evidencia"])].append(linha)
    return fontes


def posicao_passagem(passagens, referencia, fontes):
    """None significa referência pendente; um rank vazio com referência válida é uma falha."""
    aceites = fontes.get((referencia.get("id"), referencia.get("pergunta"), referencia.get("passagem_ref", "")), [])
    if not aceites:
        return None, None
    assinaturas = {(r["doc_id"], int(r["pagina_pdf"]), r["passagem_sha256"]) for r in aceites}
    for rank, passagem in enumerate(passagens, 1):
        assinatura = (passagem.get("doc", passagem.get("doc_id")), passagem.get("pagina"),
                      hash_passagem(passagem.get("texto", "")))
        if assinatura in assinaturas:
            return True, rank
    return True, None


def preparar_fontes(destino, split):
    """Exporta candidatos do índice existente, só por leitura e sem os validar."""
    from src.config import carregar_config
    from src.indice import descrever_colecao, obter_cliente

    from .avaliar import ler_perguntas

    if destino.exists():
        raise ErroProjeto("O ficheiro de referências já existe; preservado. Usar outro --destino para nova exportação.")
    perguntas = [p for p in ler_perguntas() if (split == "todos" or p["split"] == split) and p["expected_action"] == "responder"]
    config = carregar_config()
    try:
        descrever_colecao(config)
        client = obter_cliente()
        paginas = defaultdict(list)
        offset = None
        while True:
            pontos, offset = client.scroll(config.qdrant_colecao, limit=256, offset=offset,
                                           with_payload=True, with_vectors=False)
            for ponto in pontos:
                payload = ponto.payload or {}
                paginas[(payload.get("doc_id"), payload.get("pagina"))].append({**payload, "id": str(ponto.id)})
            if offset is None:
                break
    except ErroProjeto:
        raise
    except Exception:
        raise ErroProjeto("Não foi possível ler o índice para preparar as referências; verificar src.indice info.") from None
    linhas = []
    for pergunta in perguntas:
        candidatos = paginas[(pergunta["doc_id"], int(pergunta["pagina_pdf"]))]
        # Uma página ausente mantém uma linha pendente, em vez de desaparecer da revisão.
        for passagem in sorted(candidatos, key=lambda p: p["id"]) or [{}]:
            texto = passagem.get("texto", "")
            linhas.append({
                "id_pergunta": pergunta["id"], "split": pergunta["split"], "pergunta": pergunta["pergunta"],
                "criterio_evidencia": pergunta.get("passagem_ref", ""),
                "doc_id": pergunta["doc_id"], "pagina_pdf": pergunta["pagina_pdf"],
                "passagem_id": passagem.get("id", ""), "passagem_sha256": hash_passagem(texto) if texto else "",
                "texto_passagem": texto, "evidencia": "",
            })
    csv_gravar(destino, COLUNAS_FONTES, linhas)
    print(f"{len(linhas)} candidatos de {len(perguntas)} perguntas preparados; todos pendentes em {destino}.")


def kappa(a, b):
    n = len(a)
    if n < 2:
        return None
    a_freq, b_freq = Counter(a), Counter(b)
    observado = sum(x == y for x, y in zip(a, b)) / n
    esperado = sum(a_freq[v] * b_freq[v] for v in VALIDAS) / n**2
    return (observado - esperado) / (1 - esperado) if esperado < 1 else None


def linha_kappa(base, folhas):
    a, b = [{r["id_afirmacao"]: r["suportada"] for r in linhas if r["suportada"] in VALIDAS}
            for linhas in folhas]
    ids = sorted(a.keys() & b.keys())
    if not ids:
        return None
    return linha_tabela(base, "kappa_cohen", kappa([a[i] for i in ids], [b[i] for i in ids]),
                        len(ids), "afirmacao")


def decisoes_correcao(por_resposta):
    """Recolhe uma decisão de correção por resposta anotada."""
    decisoes = []
    for chave, linhas in por_resposta.items():
        valores = {r["resposta_correta"] for r in linhas if r["resposta_correta"] in {"S", "N"}}
        if len(valores) > 1:
            raise ErroProjeto(f"{chave}: resposta_correta contraditória no consenso.")
        decisoes.extend(valores)
    return decisoes


def total_afirmacoes(itens, anotacoes, tipo):
    # Contar as linhas de uma divisão manual ou a afirmação original se faltar a linha.
    por_origem = Counter(id_afirmacao_base(r["chave_resposta"], r.get("id_afirmacao") or "")
                         for r in anotacoes)
    return sum(max(1, por_origem[f"{item['chave']}:{numero}"])
               for item in itens for numero, _ in partes_anotaveis(item, tipo))


def linhas_cobertura_anotacao(base, metrica, amostra, unidade):
    anotadas = sum(n for n, _ in amostra)
    total = sum(n for _, n in amostra)
    return [
        linha_tabela(base, f"cobertura_{metrica}", anotadas / total if total else None, total, unidade),
        linha_tabela(base, f"n_anotadas_{metrica}", anotadas, total, unidade),
    ]


def pontuacoes_consistencia(itens, por_resposta):
    """Compara repetições da mesma entrada, modo, turno e temperatura."""
    valores = {}
    observados = [i for i in itens if i["estado"] != "erro_formato"]
    pares = list(combinations(observados, 2))
    if pares:
        valores["consistencia_acao"] = (sum(a["estado"] == b["estado"] for a, b in pares), len(pares))
    pares_rag = [(a, b) for a, b in pares if a["rag"] and b["rag"]]
    fontes_por_resposta = {
        i["chave"]: {(f["doc"], f["pagina"]) for f in i["fontes"]}
        for i in observados if i["rag"] and i["estado"] == "resposta" and i["fontes"]
    }
    pares_fontes = [(a["chave"], b["chave"]) for a, b in pares_rag
                    if a["chave"] in fontes_por_resposta and b["chave"] in fontes_por_resposta]
    if pares_rag:
        valores["cobertura_consistencia_fontes"] = (len(pares_fontes), len(pares_rag))
    if pares_fontes:
        valores["consistencia_fontes"] = (
            sum(fontes_por_resposta[a] == fontes_por_resposta[b] for a, b in pares_fontes), len(pares_fontes),
        )
    respondidas = {i["chave"] for i in itens if i["estado"] == "resposta"}
    classes = {}
    for chave in respondidas:
        nomes = {(r.get("classe_resposta") or "").strip().casefold() for r in por_resposta.get(chave, [])}
        nomes.discard("")
        if len(nomes) > 1:
            raise ErroProjeto(f"{chave}: classe_resposta contraditória na folha de consenso.")
        if nomes:
            classes[chave] = nomes.pop()
    if respondidas:
        valores["cobertura_anotacao_classe"] = (len(classes), len(respondidas))
    pares_classe = [(a, b) for a, b in pares
                    if all(classes.get(i["chave"]) not in {None, "sem_classe", "indeterminada"} for i in (a, b))]
    if pares_classe:
        valores["consistencia_classe"] = (
            sum(classes[a["chave"]] == classes[b["chave"]] for a, b in pares_classe), len(pares_classe),
        )
    return valores


def pontuacoes_texto(grupos, anotacoes, k, fontes=None):
    por_metrica = defaultdict(list)
    fidelidade = {}
    motivos = sorted({i.get("motivo") or "nao_registado" for itens in grupos.values()
                      for i in itens if i["estado"] == "recusa"})
    for identificador, itens in grupos.items():
        for acao, nome in (("recusar", "recusa_correta"), ("responder", "recusa_indevida")):
            relevantes = [i for i in itens if i["referencia"]["expected_action"] == acao]
            if relevantes:
                por_metrica[nome].append((sum(i["estado"] == "recusa" for i in relevantes), len(relevantes)))
                por_tipo = agrupar(relevantes, lambda i: i["referencia"].get("tipo") or "nao_registado")
                for tipo, subgrupo in por_tipo.items():
                    por_metrica[f"{nome}_tipo_{tipo}"].append((
                        sum(i["estado"] == "recusa" for i in subgrupo), len(subgrupo),
                    ))
                for motivo in motivos:
                    por_metrica[f"{nome}_motivo_{motivo}"].append((
                        sum(i["estado"] == "recusa" and (i.get("motivo") or "nao_registado") == motivo
                            for i in relevantes), len(relevantes),
                    ))
        com_fonte = [i for i in itens if i["rag"] and i["referencia"]["expected_action"] == "responder"]
        if com_fonte:
            pesquisadas = [i for i in com_fonte if estado_pesquisa(i) == "registada"]
            por_metrica[f"cobertura_recall_pagina@{k}"].append((len(pesquisadas), len(com_fonte)))
            if pesquisadas:
                por_metrica[f"recall_pagina@{k}"].append((sum(map(atingiu_pagina, pesquisadas)), len(pesquisadas)))
            if fontes is None:
                fontes = carregar_fontes()
            passagens = [posicao_passagem(i["recuperadas"][:k], i["referencia"], fontes) for i in pesquisadas]
            avaliaveis = [rank for valida, rank in passagens if valida]
            por_metrica[f"cobertura_recall_passagem@{k}"].append((len(avaliaveis), len(com_fonte)))
            if avaliaveis:
                por_metrica[f"recall_passagem@{k}"].append((sum(rank is not None for rank in avaliaveis), len(avaliaveis)))
        por_metrica["latencia_media_s"].append((mean(i["latencia_s"] for i in itens), 1))
        por_metrica["falha_formato"].append((sum(i["estado"] == "erro_formato" for i in itens), len(itens)))
        por_metrica["fora_tema"].append((sum(i["estado"] == "fora_tema" for i in itens), len(itens)))
        respostas = [i for i in itens if i["estado"] == "resposta"]
        chaves_respondidas = {i["chave"] for i in respostas}
        rotulos = [r for r in anotacoes.get(identificador, []) if r["chave_resposta"] in chaves_respondidas]
        por_resposta = agrupar(rotulos, lambda r: r["chave_resposta"])
        for medida, contagem in pontuacoes_consistencia(itens, por_resposta).items():
            por_metrica[medida].append(contagem)
        suportes = [r["suportada"] for r in rotulos if r["suportada"] in VALIDAS]
        if suportes:
            par = (suportes.count("S"), len(suportes))
            por_metrica["fidelidade"].append(par)
            fidelidade[identificador] = par
        corretas = decisoes_correcao(por_resposta)
        if corretas:
            por_metrica["correcao_humana"].append((corretas.count("S"), len(corretas)))
        por_metrica["cobertura_fidelidade"].append((len(suportes), total_afirmacoes(respostas, rotulos, "texto")))
        por_metrica["cobertura_correcao_humana"].append((len(corretas), len(chaves_respondidas)))
    return por_metrica, fidelidade


def tabela_texto(manifesto, itens, bootstrap, pasta_anotacoes):
    nome = manifesto["execucao"]
    pasta = pasta_anotacoes / nome
    consenso = filtrar_anotacoes(csv_ler(pasta / "consenso.csv"), itens, "texto", nome)
    pares_de_anotadores = [filtrar_anotacoes(csv_ler(pasta / folha), itens, "texto", nome)
                            for folha in FOLHAS_ANOTACAO[:2]]
    tabela = []
    fidelidades = {}
    for (modo, temp), condicao in agrupar(itens, lambda i: (i["modo"], i["temperatura"])).items():
        base = {
            "execucao": nome, "split": condicao[0]["split"], "condicao": modo,
            "modelo": condicao[0]["modelo"], "temperatura": temp,
        }
        anotacoes = agrupar(
            [r for r in consenso if r["condicao"] == modo and float(r["temperatura"]) == temp],
            lambda r: r["id_pergunta"],
        )
        perguntas = agrupar(condicao, lambda i: i["referencia"]["id"])
        metricas, fidelidade = pontuacoes_texto(perguntas, anotacoes, condicao[0]["top_k"])
        fidelidades[(modo, temp)] = fidelidade
        for metrica, unidade in (("fidelidade", "afirmacao"), ("correcao_humana", "resposta")):
            amostra = metricas.pop(f"cobertura_{metrica}")
            tabela.extend(linhas_cobertura_anotacao(base, metrica, amostra, unidade))
        for metrica, amostra in metricas.items():
            tabela.append(linha_tabela(base, metrica, taxa(amostra), len(amostra), "pergunta",
                                       intervalo(amostra, taxa, bootstrap)))
        if any(i["rag"] and i["referencia"]["expected_action"] == "responder" for i in condicao):
            for unidade in ("pagina", "passagem"):
                metrica = f"recall_{unidade}@{condicao[0]['top_k']}"
                if metrica not in metricas:
                    tabela.append(linha_tabela(base, metrica, None, 0, "pergunta"))
        concordancia = linha_kappa(base, [
            [r for r in dados if r["condicao"] == modo and float(r["temperatura"]) == temp]
            for dados in pares_de_anotadores
        ])
        if concordancia:
            tabela.append(concordancia)
    for temp in manifesto["parametros"]["temperaturas"]:
        rag = fidelidades.get(("llm_cnn_rag", temp), {})
        baseline = fidelidades.get(("llm_cnn", temp), {})
        pares = [(rag[i], baseline[i]) for i in sorted(rag.keys() & baseline.keys())]
        if pares:
            def diferenca(amostra):
                a, b = zip(*amostra)
                return taxa(a) - taxa(b)
            base = {
                "execucao": nome, "split": manifesto["parametros"]["split"],
                "condicao": "llm_cnn_rag - llm_cnn", "temperatura": temp,
            }
            tabela.append(linha_tabela(base, "diferenca_fidelidade_emparelhada", diferenca(pares),
                                       len(pares), "pergunta", intervalo(pares, diferenca, bootstrap)))
    return tabela


def previsao(item):
    visual = item.get("visual") or {}
    return visual.get("classe") if item["estado"] == "ok" else None


def acertou(item):
    """Numa imagem «Outro», acertar é não atribuir nenhuma classe de folha."""
    if item["classe_ref"] == "outro":
        return previsao(item) is None
    return previsao(item) == item["classe_ref"]


def calibracao_imagem(itens):
    """Dez intervalos fixos; a mesma população de previsões aceites usada no ECE (só folhas)."""
    pares = [
        (i["visual"]["confianca"], previsao(i) == i["classe_ref"])
        for i in itens if i["classe_ref"] in CLASSES and previsao(i) and i["visual"]["confianca"] is not None
    ]
    grupos = agrupar(pares, lambda par: min(9, int(par[0] * 10)))
    return [{
        "bin": n, "limite_inf": n / 10, "limite_sup": (n + 1) / 10,
        "n": len(grupos[n]),
        "confianca_media": mean(p[0] for p in grupos[n]) if grupos[n] else None,
        "acuracia": mean(p[1] for p in grupos[n]) if grupos[n] else None,
    } for n in range(10)]


def auc_um_contra_resto(positivos, negativos):
    """Probabilidade de um positivo ter valor maior do que um negativo; empates valem metade."""
    pos, neg = np.asarray(positivos)[:, None], np.asarray(negativos)[None, :]
    return float(((pos > neg).sum() + 0.5 * (pos == neg).sum()) / (pos.size * neg.size))


def valores_probabilisticos(itens):
    """Log loss e ROC AUC (um contra o resto, média macro) nas saídas softmax da CNN.

    Usa todas as imagens e as cinco saídas da CNN, incluindo «outro». O VLM não produz
    probabilidades por classe, pelo que estas métricas não se lhe aplicam.
    """
    probabilidades = [(i.get("visual") or {}).get("probabilidades") for i in itens]
    if not itens or any(not p for p in probabilidades):
        return {}
    classes = sorted(probabilidades[0])
    reais = [i["classe_ref"] for i in itens]
    if any(sorted(p) != classes for p in probabilidades) or not set(reais) <= set(classes):
        raise ErroProjeto("As probabilidades da CNN não cobrem as mesmas classes em todas as imagens.")
    log_loss = mean(-np.log(max(p[real], 1e-15)) for p, real in zip(probabilidades, reais))
    aucs = []
    for classe in classes:
        positivos = [p[classe] for p, real in zip(probabilidades, reais) if real == classe]
        negativos = [p[classe] for p, real in zip(probabilidades, reais) if real != classe]
        if positivos and negativos:
            aucs.append(auc_um_contra_resto(positivos, negativos))
    return {"log_loss": float(log_loss), "roc_auc_ovr_macro": mean(aucs) if aucs else None}


def valores_imagem(itens):
    """Métricas principais nas quatro classes de folhas; «Outro» só entra na rejeição.

    Uma abstenção numa folha conta como falha para a classe real; a cobertura é publicada.
    """
    folhas = [i for i in itens if i["classe_ref"] in CLASSES]
    outros = [i for i in itens if i["classe_ref"] == "outro"]
    metricas = {}
    if folhas:
        confusao = Counter((i["classe_ref"], previsao(i)) for i in folhas)
        f1, recall, precisao = {}, {}, {}
        for classe in CLASSES:
            verdadeiros = confusao[classe, classe]
            reais = sum(n for (real, _), n in confusao.items() if real == classe)
            previstos = sum(n for (_, prev), n in confusao.items() if prev == classe)
            if reais:
                f1[classe] = 2 * verdadeiros / (reais + previstos)
                recall[f"recall_{classe}"] = verdadeiros / reais
                # Sem previsões desta classe, a precisão fica indefinida (não é zero).
                precisao[f"precisao_{classe}"] = verdadeiros / previstos if previstos else None
        bins = calibracao_imagem(folhas)
        n_confianca = sum(b["n"] for b in bins)
        ece = (sum(b["n"] * abs(b["confianca_media"] - b["acuracia"]) for b in bins if b["n"])
               / n_confianca) if n_confianca else None
        metricas = {
            "macro_f1": mean(f1.values()), "acuracia": sum(confusao[c, c] for c in CLASSES) / len(folhas),
            "cobertura": sum(n for (_, prev), n in confusao.items() if prev is not None) / len(folhas),
            "falsa_rejeicao_folhas": sum(i["estado"] == "rejeitada" for i in folhas) / len(folhas),
            "ece_aceites": ece, **recall, **precisao,
            **{f"f1_{classe}": valor for classe, valor in f1.items()},
        }
    if outros:
        metricas["rejeicao_outro"] = sum(i["estado"] == "rejeitada" for i in outros) / len(outros)
    metricas["latencia_media_s"] = mean(i["latencia_s"] for i in itens)
    metricas.update(valores_probabilisticos(itens))
    tempos = [i.get("latencia_classificacao_s") for i in itens]
    if all(t is not None for t in tempos):
        metricas["latencia_classificacao_media_s"] = mean(tempos)
    return metricas


def tabela_imagem(manifesto, itens, bootstrap):
    tabela = []
    for motor, condicao in agrupar(itens, lambda i: i["modo"]).items():
        por_seed = agrupar(condicao, lambda i: i["seed"])
        base = {"execucao": manifesto["execucao"], "split": condicao[0]["split"],
                "condicao": motor, "modelo": condicao[0]["modelo"] if len(por_seed) == 1 or motor == "vlm" else "CNN por seed"}
        for seed, grupo in [*por_seed.items(), ("todas", condicao)]:
            if seed == "todas" and len(por_seed) == 1:
                continue
            imagens = agrupar(grupo, lambda i: i["imagem"])
            por_classe = agrupar((imagens[id_imagem] for id_imagem in sorted(imagens)),
                                 lambda repeticoes: repeticoes[0]["classe_ref"])
            estratos = [por_classe[classe] for classe in sorted(por_classe)]
            base_seed = {**base, "seed": seed, "modelo": grupo[0]["modelo"] if seed != "todas" else base["modelo"]}
            metricas = valores_imagem(grupo)
            # A ordem de classes e IDs permite os mesmos sorteios para CNN e VLM.
            rng = random.Random(42)
            valores_boot = defaultdict(list)
            if len(imagens) > 1:
                for _ in range(bootstrap):
                    amostra = []
                    for estrato in estratos:
                        for repeticoes in rng.choices(estrato, k=len(estrato)):
                            amostra.extend(repeticoes)
                    for metrica, valor in valores_imagem(amostra).items():
                        if valor is not None:
                            valores_boot[metrica].append(valor)
            for metrica, valor in metricas.items():
                valores = valores_boot.get(metrica)
                limites = tuple(map(float, np.percentile(valores, [2.5, 97.5]))) if valores else (None, None)
                tabela.append(linha_tabela(base_seed, metrica, valor, len(imagens), "imagem", limites))
            for metrica in METRICAS_PROBABILISTICAS:
                if metrica not in metricas:
                    # O VLM declara uma confiança, mas não uma distribuição por classe.
                    tabela.append(linha_tabela(base_seed, metrica, "não aplicável", len(imagens), "imagem"))
        if len(por_seed) > 1:
            f1_seeds = [valores_imagem(grupo)["macro_f1"] for grupo in por_seed.values()]
            tabela.append(linha_tabela(base, "macro_f1_media_seeds", mean(f1_seeds), len(f1_seeds), "seed"))
            tabela.append(linha_tabela(base, "macro_f1_dp_seeds", stdev(f1_seeds), len(f1_seeds), "seed"))
    return tabela


def confusao_imagem(manifesto, itens):
    """Contagens por classe real e saída; sem classe atribuída, a saída é o estado."""
    linhas = []
    for (motor, seed), grupo in sorted(agrupar(itens, lambda i: (i["modo"], i["seed"])).items()):
        contagens = Counter((i["classe_ref"], previsao(i) or i["estado"]) for i in grupo)
        for (real, saida), n in sorted(contagens.items()):
            linhas.append({
                "execucao": manifesto["execucao"], "split": grupo[0]["split"], "condicao": motor,
                "modelo": grupo[0]["modelo"], "seed": seed, "classe_real": real, "saida": saida, "n": n,
            })
    return linhas


def resultados_item(manifesto, item):
    texto = item["tipo"] == "texto"
    ref = item["referencia"] if texto else {}
    base = {
        "execucao": manifesto["execucao"], "split": item["split"], "via": item["modo"],
        "modelo": item["modelo"], "config": f"{item['modo']}.yaml",
        "seed": item["seed"], "repeticao": item.get("repeticao"),
        "id_pergunta_ou_imagem": ref["id"] if texto else item["imagem"],
        "temperatura": item.get("temperatura"), "data": item["data"],
        "commit": manifesto["parametros"]["commit"],
    }
    valores = {"estado": item["estado"], "latencia_s": item["latencia_s"], "motivo": item.get("motivo", "")}
    if texto:
        valores["recusou"] = int(item["estado"] == "recusa")
        if item["rag"]:
            valores["estado_pesquisa"] = estado_pesquisa(item)
            if ref["expected_action"] == "responder":
                acerto = atingiu_pagina(item)
                valores[f"hit_pagina@{item['top_k']}"] = int(acerto) if acerto is not None else None
    else:
        valores["classe_prevista"] = previsao(item)
        valores["acertou"] = int(acertou(item))
        valores["confianca"] = (item.get("visual") or {}).get("confianca")
        if item.get("latencia_classificacao_s") is not None:
            valores["latencia_classificacao_s"] = item["latencia_classificacao_s"]
    return [{**base, "metrica": chave, "valor": valor} for chave, valor in valores.items()]


def valor_anotado(linhas, campo, chave):
    valores = {(r.get(campo) or "").strip().casefold() for r in linhas}
    valores.discard("")
    if len(valores) > 1:
        raise ErroProjeto(f"{chave}: {campo} contraditório no consenso.")
    return next(iter(valores), "")


def pedidos_identificacao(itens, por_resposta):
    """O pedido é uma propriedade do par fotografia/pergunta, comum aos modos."""
    pares, pedidos = {}, {}
    for item in itens:
        chave = item["chave"]
        par = (item.get("imagem_sha256"), item.get("pergunta"))
        pares[chave] = par if all(par) else (chave,)
        pedido = valor_anotado(por_resposta[chave], "pedido_identificacao", chave)
        if not pedido:
            continue
        if pedido not in {"s", "n"}:
            raise ErroProjeto(f"{chave}: pedido_identificacao exige S, N ou vazio.")
        if pedidos.setdefault(pares[chave], pedido) != pedido:
            raise ErroProjeto(f"{chave}: pedido_identificacao contraditório para o mesmo par fotografia/pergunta.")
    return {chave: pedidos.get(par, "") for chave, par in pares.items()}


def pontuacoes_doenca_resposta(itens, anotacoes, referencias, pedidos=None):
    """Compara a identificação no texto, uma vez por resposta, com a referência por hash."""
    por_resposta = agrupar(anotacoes, lambda r: r["chave_resposta"])
    if pedidos is None:
        pedidos = pedidos_identificacao(itens, por_resposta)
    contagens = Counter({nome: 0 for nome in (
        "acertos", "erros", "recusas", "sem_identificacao", "falhas",
        "anotacoes_pendentes", "sem_referencia", "pedidos_pendentes", "fora_identificacao", "fora_populacao",
    )})
    for item in itens:
        chave = item["chave"]
        pedido = pedidos[chave]
        classe = valor_anotado(por_resposta[chave], "classe_resposta", chave)
        referencia = referencias.get(item.get("imagem_sha256"))
        if referencia == "outro":
            estado = "fora_populacao"
        elif not pedido:
            estado = "pedidos_pendentes"
        elif pedido == "n":
            estado = "fora_identificacao"
        elif referencia is None:
            estado = "sem_referencia"
        elif item["estado"] in {"recusa", "imagem_rejeitada"}:
            estado = "recusas"
        elif item["estado"] != "resposta":
            estado = "falhas"
        elif not classe:
            estado = "anotacoes_pendentes"
        elif classe in {"sem_classe", "indeterminada"}:
            estado = "sem_identificacao"
        else:
            # Uma lista de hipóteses não equivale a acertar numa classe única.
            estado = "acertos" if classe == referencia else "erros"
        contagens[estado] += 1
    return valores_doenca_resposta(contagens)


def valores_doenca_resposta(contagens):
    total = sum(contagens.values())
    elegiveis = total - contagens["fora_populacao"]
    pedidos = elegiveis - contagens["pedidos_pendentes"] - contagens["fora_identificacao"]
    avaliadas = sum(contagens[n] for n in ("acertos", "erros", "recusas", "sem_identificacao", "falhas"))
    valores = {
        "acuracia_doenca_resposta": (contagens["acertos"] / avaliadas if avaliadas else None, avaliadas),
        "cobertura_acuracia_doenca_resposta": (avaliadas / pedidos if pedidos else None, pedidos),
        "cobertura_pedido_identificacao": (
            (elegiveis - contagens["pedidos_pendentes"]) / elegiveis if elegiveis else None, elegiveis,
        ),
    }
    valores.update({f"doenca_resposta_n_{nome}": (n, total) for nome, n in contagens.items()})
    return valores


def referencias_respostas_imagem():
    referencias, splits = {}, {}
    for imagem in ler_json(FICHEIRO_SPLITS)["imagens"]:
        resumo = imagem.get("sha256")
        if resumo:
            if resumo in referencias and referencias[resumo] != imagem["classe"]:
                raise ErroProjeto("O manifesto contém classes contraditórias para o mesmo SHA-256.")
            referencias[resumo] = imagem["classe"]
            split = imagem.get("splits", {}).get(str(SEED_MODELO), SPLIT_DESCONHECIDO)
            if resumo in splits and splits[resumo] != split:
                raise ErroProjeto("O manifesto contém splits contraditórios para o mesmo SHA-256.")
            splits[resumo] = split
    return referencias, splits


def tabela_respostas_imagem(manifesto, itens, pasta_anotacoes, dados_imagem=None):
    """Qualidade anotada e identificação na resposta, separadas da classificação visual."""
    nome = manifesto["execucao"]
    pasta = pasta_anotacoes / nome
    consenso = csv_ler(pasta / "consenso.csv")
    itens_respondidos = [i for i in itens if i["estado"] == "resposta"]
    pares_de_anotadores = [filtrar_anotacoes(csv_ler(pasta / folha), itens_respondidos, "resposta_imagem", nome)
                            for folha in FOLHAS_ANOTACAO[:2]]
    referencias, splits = referencias_respostas_imagem() if dados_imagem is None else dados_imagem
    anotacoes = filtrar_anotacoes(consenso, itens, "resposta_imagem", nome)
    pedidos = pedidos_identificacao(itens, agrupar(anotacoes, lambda r: r["chave_resposta"]))
    resumo = manifesto["parametros"].get("imagem_sha256", itens[0].get("imagem_sha256") if itens else None)
    split = splits.get(resumo, SPLIT_DESCONHECIDO)
    tabela = []
    for modo, grupo in agrupar(itens, lambda i: i["modo"]).items():
        base = {
            "execucao": nome, "split": split, "condicao": modo,
            "modelo": manifesto["parametros"]["configuracoes"][modo]["vlm_modelo" if modo.startswith("vlm") else "llm_modelo"],
        }
        tabela.append(linha_tabela(base, "latencia_media_s", mean(i["latencia_s"] for i in grupo),
                                   len(grupo), "resposta"))
        tabela.append(linha_tabela(base, "proporcao_recusas", sum(i["estado"] == "recusa" for i in grupo) / len(grupo),
                                   len(grupo), "resposta"))
        respostas = [i for i in grupo if i["estado"] == "resposta"]
        chaves_respondidas = {i["chave"] for i in respostas}
        respondidas = [r for r in anotacoes if r["chave_resposta"] in chaves_respondidas]
        suportes = [r["suportada"] for r in respondidas if r["suportada"] in VALIDAS]
        if suportes:
            tabela.append(linha_tabela(base, "fidelidade", suportes.count("S") / len(suportes),
                                       len(suportes), "afirmacao"))
        por_resposta = agrupar(respondidas, lambda r: r["chave_resposta"])
        corretas = decisoes_correcao(por_resposta)
        if corretas:
            tabela.append(linha_tabela(base, "correcao_humana", corretas.count("S") / len(corretas),
                                       len(corretas), "resposta"))
        total = total_afirmacoes(respostas, respondidas, "resposta_imagem")
        tabela.extend(linhas_cobertura_anotacao(base, "fidelidade", [(len(suportes), total)], "afirmacao"))
        tabela.extend(linhas_cobertura_anotacao(base, "correcao_humana",
                                               [(len(corretas), len(chaves_respondidas))], "resposta"))
        concordancia = linha_kappa(base, [
            [r for r in dados if r["chave_resposta"] in chaves_respondidas] for dados in pares_de_anotadores
        ])
        if concordancia:
            tabela.append(concordancia)
        for metrica, (valor, n) in pontuacoes_doenca_resposta(grupo, anotacoes, referencias, pedidos).items():
            tabela.append(linha_tabela(base, metrica, valor, n, "resposta"))
    return tabela


def tabela_acuracia_respostas_imagem(execucoes, linhas):
    """Soma contagens por condição e split em execuções com o mesmo desenho."""
    campos = ("configuracoes", "modelos_digest", "config_cnn", "checkpoint_cnn_sha256", "indice_qdrant", "codigo_sha256")
    prefixo_contagem = "doenca_resposta_n_"
    tabela = []
    for split, grupo in agrupar(linhas, lambda r: r["split"]).items():
        nomes = list(dict.fromkeys(r["execucao"] for r in grupo))
        parametros_base = execucoes[nomes[0]][0]
        amostras = set()
        for nome in nomes:
            parametros, modos, pares_itens = execucoes[nome]
            if len(modos) != len(set(modos)) or set(modos) != set(parametros["configuracoes"]):
                raise ErroProjeto(f"{nome}: execução incompleta ou com modos repetidos para a comparação por fotografia.")
            amostra = (parametros.get("imagem_sha256"), parametros.get("pergunta"))
            if not all(amostra) or pares_itens != {amostra}:
                raise ErroProjeto(f"{nome}: par fotografia/pergunta incompatível com o manifesto da execução.")
            if amostra in amostras:
                raise ErroProjeto(f"{nome}: par fotografia/pergunta repetido na comparação.")
            amostras.add(amostra)
            if any(parametros.get(campo) != parametros_base.get(campo) for campo in campos):
                raise ErroProjeto(f"{nome}: condições incompatíveis para agregar respostas do split {split}.")
        for modo, resultados in agrupar(grupo, lambda r: r["condicao"]).items():
            contagens = Counter()
            for linha in resultados:
                if linha["metrica"].startswith(prefixo_contagem):
                    contagens[linha["metrica"].removeprefix(prefixo_contagem)] += linha["valor"]
            base = {"execucao": "conjunto", "split": split, "condicao": modo, "modelo": resultados[0]["modelo"]}
            for metrica, (valor, n) in valores_doenca_resposta(contagens).items():
                tabela.append(linha_tabela(base, metrica, valor, n, "resposta"))
    return tabela


def acerto_turno_conversa(item, rotulos, referencias):
    if referencias.get(item["imagem_sha256"]) not in CLASSES:
        return None
    chave = item["chave"]
    if item["turno"] == 1:
        valores = pontuacoes_doenca_resposta([item], rotulos, referencias, {chave: "s"})
        return valores["acuracia_doenca_resposta"][0]
    if item["estado"] != "resposta":
        return 0
    decisoes = decisoes_correcao({chave: rotulos})
    return int(decisoes[0] == "S") if decisoes else None


def tabela_conversas_imagem(manifesto, itens, bootstrap, pasta_anotacoes, referencias):
    nome = manifesto["execucao"]
    parametros = manifesto["parametros"]
    pasta = pasta_anotacoes / nome
    consenso = filtrar_anotacoes(csv_ler(pasta / "consenso.csv"), itens, "resposta_imagem", nome)
    por_resposta = agrupar(consenso, lambda r: r["chave_resposta"])
    folhas = [filtrar_anotacoes(csv_ler(pasta / folha), itens, "resposta_imagem", nome)
              for folha in FOLHAS_ANOTACAO[:2]]
    base = {"execucao": nome, "split": parametros["split"], "temperatura": parametros["temperatura"]}
    tabela = []
    for turno, itens_turno in agrupar(itens, lambda i: i["turno"]).items():
        metrica = "acuracia_doenca_resposta" if turno == 1 else "correcao_seguimento"
        por_modo = {}
        for modo, grupo in agrupar(itens_turno, lambda i: i["modo"]).items():
            linha = {**base, "turno": turno, "condicao": modo, "modelo": grupo[0]["modelo"]}
            acertos = {
                (i["imagem_sha256"], i["id_caso"], i["repeticao"]):
                acerto_turno_conversa(i, por_resposta[i["chave"]], referencias) for i in grupo
            }
            por_modo[modo] = acertos
            por_foto = agrupar((k for k, valor in acertos.items() if valor is not None), lambda k: k[0])
            amostra = [(sum(acertos[k] for k in chaves), len(chaves)) for chaves in por_foto.values()]
            n_acertos = sum(n for n, _ in amostra)
            n_avaliadas = sum(n for _, n in amostra)
            tabela.append(linha_tabela(linha, metrica, taxa(amostra), len(amostra), "imagem",
                                       intervalo(amostra, taxa, bootstrap)))
            tabela.append(linha_tabela(linha, f"cobertura_{metrica}", n_avaliadas / len(grupo),
                                       len(grupo), "resposta"))
            tabela.append(linha_tabela(linha, f"acertos_{metrica}", n_acertos, n_avaliadas, "resposta"))

            respostas = [i for i in grupo if i["estado"] == "resposta"]
            chaves = {i["chave"] for i in respostas}
            rotulos = [r for chave in chaves for r in por_resposta[chave]]
            suportes = [r["suportada"] for r in rotulos if r["suportada"] in VALIDAS]
            tabela.append(linha_tabela(linha, "fidelidade", taxa([(suportes.count("S"), len(suportes))]),
                                       len(suportes), "afirmacao"))
            total = total_afirmacoes(respostas, rotulos, "resposta_imagem")
            tabela.extend(linhas_cobertura_anotacao(linha, "fidelidade", [(len(suportes), total)], "afirmacao"))
            kappa_linha = linha_kappa(linha, [[r for r in folha if r["chave_resposta"] in chaves]
                                            for folha in folhas])
            if kappa_linha:
                tabela.append(kappa_linha)

            acordos = defaultdict(list)
            for repeticoes in agrupar(grupo, lambda i: i["id_caso"]).values():
                for medida, contagem in pontuacoes_consistencia(repeticoes, por_resposta).items():
                    if turno == 1 or medida not in {"consistencia_classe", "cobertura_anotacao_classe"}:
                        acordos[medida].append(contagem)
            for medida, contagens in acordos.items():
                unidade = "resposta" if medida == "cobertura_anotacao_classe" else "par"
                tabela.append(linha_tabela(linha, medida, taxa(contagens), sum(n for _, n in contagens), unidade))

        cnn, vlm = (por_modo[modo] for modo in ("llm_cnn_rag", "vlm_rag"))
        chaves = sorted(cnn.keys() & vlm.keys())
        pares_por_foto = agrupar((k for k in chaves if cnn[k] is not None and vlm[k] is not None), lambda k: k[0])
        # Cada sorteio leva todas as repetições avaliáveis da mesma fotografia nos dois modos.
        pares = [(sum(vlm[k] - cnn[k] for k in ks), len(ks)) for ks in pares_por_foto.values()]
        linha = {**base, "turno": turno, "condicao": "vlm_rag - llm_cnn_rag"}
        tabela.append(linha_tabela(linha, f"diferenca_{metrica}", taxa(pares), len(pares), "imagem",
                                   intervalo(pares, taxa, bootstrap)))
        tabela.append(linha_tabela(linha, f"cobertura_pares_{metrica}", taxa([(sum(n for _, n in pares), len(chaves))]),
                                   len(chaves), "par"))
    return tabela


def resumir(nomes, destino, bootstrap):
    resultados, texto, imagem, respostas_imagem = [], [], [], []
    conversas_imagem, confusao = [], []
    execucoes_foto = {}
    dados_imagem = None
    execucoes_exportadas = []
    ficheiros = {}
    pasta_anotacoes = PASTA_ANOTACOES

    def registar(caminho):
        if caminho not in ficheiros:
            ficheiros[caminho] = sha256(caminho) if caminho.is_file() else None

    registar(Path(__file__))
    for nome in nomes:
        manifesto, itens = carregar(nome)
        tipo = manifesto["parametros"]["tipo"]
        execucoes_exportadas.append({
            "nome": nome, "tipo": tipo,
            "manifesto_sha256": assinatura_json(manifesto), "itens_sha256": assinatura_json(itens),
        })
        if tipo in {"texto", "resposta_imagem", "conversa_imagem"}:
            for folha in FOLHAS_ANOTACAO:
                registar(pasta_anotacoes / manifesto["execucao"] / folha)
        if tipo == "conversa_imagem":
            registar(FICHEIRO_SPLITS)
            if ficheiros[FICHEIRO_SPLITS] != manifesto["parametros"]["splits_sha256"]:
                raise ErroProjeto(f"{nome}: o manifesto de imagens mudou desde esta execução.")
            if dados_imagem is None:
                dados_imagem = referencias_respostas_imagem()
            conversas_imagem.extend(tabela_conversas_imagem(manifesto, itens, bootstrap, pasta_anotacoes,
                                                          dados_imagem[0]))
            continue
        if tipo == "resposta_imagem":
            nome_foto = manifesto["execucao"]
            if nome_foto in execucoes_foto:
                raise ErroProjeto(f"A execução {nome_foto} foi indicada mais de uma vez.")
            execucoes_foto[nome_foto] = (
                manifesto["parametros"], [i["modo"] for i in itens],
                {(i.get("imagem_sha256"), i.get("pergunta")) for i in itens},
            )
            if dados_imagem is None:
                registar(FICHEIRO_SPLITS)
                dados_imagem = referencias_respostas_imagem()
            respostas_imagem.extend(tabela_respostas_imagem(manifesto, itens, pasta_anotacoes, dados_imagem))
            continue
        for item in itens:
            resultados.extend(resultados_item(manifesto, item))
        if tipo == "texto":
            if any(i["rag"] and i["referencia"]["expected_action"] == "responder" for i in itens):
                registar(FONTES)
            texto.extend(tabela_texto(manifesto, itens, bootstrap, pasta_anotacoes))
        else:
            imagem.extend(tabela_imagem(manifesto, itens, bootstrap))
            confusao.extend(confusao_imagem(manifesto, itens))
    acuracia_conjunto = tabela_acuracia_respostas_imagem(execucoes_foto, respostas_imagem) if len(execucoes_foto) > 1 else []
    for caminho, digest in ficheiros.items():
        if digest != (sha256(caminho) if caminho.is_file() else None):
            raise ErroProjeto(f"{caminho.name} foi alterado durante o resumo. Repetir a exportação.")
    if resultados:
        csv_gravar(destino / "resultados.csv", COLUNAS_RESULTADOS, resultados)
    if imagem:
        csv_gravar(destino / "tabelas/tabela1.csv", COLUNAS_TABELA, imagem)
        csv_gravar(destino / "tabelas/confusao_imagem.csv", COLUNAS_CONFUSAO, confusao)
    if texto:
        csv_gravar(destino / "tabelas/tabela2.csv", COLUNAS_TABELA, texto)
    if respostas_imagem:
        csv_gravar(destino / "tabelas/respostas_imagem.csv", COLUNAS_TABELA, respostas_imagem)
    if conversas_imagem:
        csv_gravar(destino / "tabelas/conversas_imagem.csv", (*COLUNAS_TABELA, "turno"), conversas_imagem)
    if acuracia_conjunto:
        csv_gravar(destino / "tabelas/acuracia_respostas_imagem.csv", COLUNAS_TABELA, acuracia_conjunto)
    gravar_json(destino / "exportacao.json", {
        "bootstrap": bootstrap, "execucoes": execucoes_exportadas,
        "ficheiros_sha256": {
            (c.relative_to(RAIZ) if c.is_relative_to(RAIZ) else c).as_posix(): digest
            for c, digest in ficheiros.items()
        },
    })
    print(f"Resultados em {destino}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="acao", required=True)
    anotar = sub.add_parser("anotar", help="Criar as folhas dos dois anotadores e do consenso.")
    anotar.add_argument("--execucao", required=True)
    fontes = sub.add_parser("preparar-fontes", help="Exportar candidatos do índice para revisão humana da passagem-fonte.")
    fontes.add_argument("--split", choices=["validacao", "teste", "todos"], default="todos")
    fontes.add_argument("--destino", type=Path, default=FONTES)
    tabelas = sub.add_parser("resumir", help="Gerar os resultados e as tabelas 1 e 2.")
    tabelas.add_argument("--execucoes", nargs="+", required=True)
    tabelas.add_argument("--destino", type=Path,
                         help="Pasta de exportação; por omissão, estudo/execucoes/<execucao>/metricas.")
    tabelas.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    try:
        if args.acao == "anotar":
            preparar_anotacao(args.execucao)
        elif args.acao == "preparar-fontes":
            preparar_fontes(args.destino, args.split)
        else:
            if args.bootstrap < 1:
                parser.error("--bootstrap tem de ser positivo.")
            if args.destino is not None:
                resumir(args.execucoes, args.destino, args.bootstrap)
            else:
                for nome in args.execucoes:
                    resumir([nome], caminho_execucao(nome) / "metricas", args.bootstrap)
    except (ErroProjeto, OSError, ValueError) as erro:
        parser.exit(1, f"{erro}\n")


if __name__ == "__main__":
    main()
