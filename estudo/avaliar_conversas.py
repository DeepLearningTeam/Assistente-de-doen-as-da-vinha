"""Comparar os dois modos RAG em conversas de identificação e seguimento."""
import argparse
import re
from pathlib import Path

from src.apoio import ErroProjeto, RAIZ, ler_json, sha256
from src.imagem import config_cnn, ler_imagem
from src.indice import descrever_colecao
from src.modelos import digest_modelo
from src.rag import responder

from . import FICHEIRO_SPLITS, PASTA_DADOS, PASTA_IMAGENS
from .avaliar import gravar_item, preparar_execucao
from .config import carregar_config
from .metricas import csv_ler, preparar_anotacao, referencias_respostas_imagem
from .preparar_cnn import validar_checkpoint

CASOS = PASTA_DADOS / "perguntas/casos_conversa.csv"
MODOS = ("llm_cnn_rag", "vlm_rag")
COLUNAS = ("id_caso", "foto", "pergunta_1", "pergunta_2", "conjunto")


def ler_casos(ficheiro, conjunto, escolhidos=()):
    linhas = csv_ler(ficheiro)
    if not linhas or not set(COLUNAS) <= linhas[0].keys():
        raise ErroProjeto(f"O CSV de casos deve conter {', '.join(COLUNAS)} e pelo menos uma linha.")

    _, splits = referencias_respostas_imagem()
    pasta = PASTA_IMAGENS.resolve()
    casos = {}
    ids = set()
    faltam = []
    for linha in linhas:
        caso = {campo: (linha[campo] or "").strip() for campo in COLUNAS}
        identificador = caso["id_caso"]
        if caso["conjunto"] != conjunto or (escolhidos and identificador not in escolhidos):
            continue
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", identificador) or identificador.casefold() in ids:
            raise ErroProjeto(f"ID de caso inválido ou duplicado: {identificador}.")
        ids.add(identificador.casefold())
        if any(not 1 <= len(caso[campo]) <= 2000 for campo in ("pergunta_1", "pergunta_2")):
            raise ErroProjeto(f"{identificador}: preencher as duas perguntas, até 2000 carateres cada.")
        foto = (pasta / caso["foto"]).resolve()
        if not foto.is_relative_to(pasta) or Path(caso["foto"]).is_absolute():
            raise ErroProjeto(f"{identificador}: indicar a fotografia relativamente a {pasta}.")
        if not foto.is_file():
            faltam.append(f"{identificador} ({caso['foto']})")
            continue
        digest = sha256(foto)
        if conjunto != "piloto" and splits.get(digest) != conjunto:
            raise ErroProjeto(f"{identificador}: a fotografia não pertence ao conjunto {conjunto} do manifesto.")
        casos[identificador] = {**caso, "foto": foto.relative_to(pasta).as_posix(), "imagem_sha256": digest}
    if faltam:
        raise ErroProjeto(f"Fotografias em falta em {pasta}: {', '.join(faltam)}.")
    if not casos or set(escolhidos) - casos.keys():
        raise ErroProjeto(f"Não foram encontrados todos os casos pedidos no conjunto {conjunto}.")
    return list(casos.values())


def avaliar(args):
    casos = ler_casos(args.casos, args.conjunto, args.caso)
    configuracoes = {modo: carregar_config(modo, temperatura=args.temperatura) for modo in MODOS}
    cnn = config_cnn()
    checkpoint = validar_checkpoint(RAIZ / cnn.checkpoint)
    try:
        indice = descrever_colecao(configuracoes[MODOS[0]])
    except Exception:
        raise ErroProjeto("Não foi possível validar o Qdrant. Executar src.indice info.") from None
    pasta = preparar_execucao(args.execucao, {
        "tipo": "conversa_imagem", "split": args.conjunto, "casos": casos,
        "temperatura": args.temperatura, "repeticoes": args.repeticoes,
        "configuracoes": {modo: cfg.model_dump() for modo, cfg in configuracoes.items()},
        "modelos_digest": {modo: digest_modelo(cfg, cfg.modelo) for modo, cfg in configuracoes.items()},
        "config_cnn": cnn.model_dump(mode="json"), "checkpoint_cnn_sha256": checkpoint,
        "indice_qdrant": indice, "splits_sha256": sha256(FICHEIRO_SPLITS),
        "itens_previstos": 2 * len(casos) * len(MODOS) * args.repeticoes,
    })
    for caso in casos:
        foto = PASTA_IMAGENS / caso["foto"]
        if sha256(foto) != caso["imagem_sha256"]:
            raise ErroProjeto(f"A fotografia do caso {caso['id_caso']} mudou durante a execução.")
        imagem = ler_imagem(foto)
        for modo, base in configuracoes.items():
            for repeticao in range(1, args.repeticoes + 1):
                config = base.model_copy(update={"seed": base.seed + repeticao - 1})
                prefixo = f"{caso['id_caso']}_{modo}_r{repeticao}"
                dados = {
                    "tipo": "conversa_imagem", "id_caso": caso["id_caso"], "imagem": caso["foto"],
                    "imagem_sha256": caso["imagem_sha256"], "split": args.conjunto, "modo": modo,
                    "modelo": config.modelo, "repeticao": repeticao, "temperatura": config.temperatura,
                    "seed": config.seed, "rag": config.rag,
                }
                primeira = caso["pergunta_1"]
                chave = f"{prefixo}_t1"
                gravar_item(pasta, chave, {**dados, "turno": 1, "pergunta": primeira}, lambda: responder(
                    primeira, modo, imagem=imagem, config=config, registar=True,
                ).model_dump())

                # O turno guardado também permite retomar a conversa após uma interrupção.
                anterior = ler_json(pasta / "itens" / f"{chave}.json")
                resposta = {campo: anterior[campo] for campo in ("estado", "texto", "visual", "partes", "correcao")
                            if campo in anterior}
                historico = ({"pergunta": primeira, "modo": modo, "com_foto": True,
                              "nova_foto": bool(resposta.get("visual")), "resposta": resposta},)
                seguimento = caso["pergunta_2"]
                gravar_item(pasta, f"{prefixo}_t2", {**dados, "turno": 2, "pergunta": seguimento,
                                                   "turno_anterior": chave}, lambda: responder(
                    seguimento, modo, historico=historico, nova_foto=False, config=config, registar=True,
                ).model_dump())
    preparar_anotacao(args.execucao)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execucao", required=True)
    parser.add_argument("--casos", type=Path, default=CASOS)
    parser.add_argument("--conjunto", choices=("piloto", "validacao", "holdout"), default="piloto")
    parser.add_argument("--caso", nargs="+", default=(), help="Selecionar IDs do piloto ou da validação.")
    parser.add_argument("--repeticoes", type=int, default=3)
    parser.add_argument("--temperatura", type=float, default=0.0)
    args = parser.parse_args()
    if args.repeticoes < 1 or not 0 <= args.temperatura <= 2:
        parser.error("Indicar repetições positivas e temperatura entre 0 e 2.")
    if args.caso and args.conjunto == "holdout":
        parser.error("Fixar os casos do holdout no CSV antes de iniciar a avaliação.")
    try:
        avaliar(args)
    except (ErroProjeto, OSError, ValueError) as erro:
        parser.exit(1, f"{erro}\n")


if __name__ == "__main__":
    main()
