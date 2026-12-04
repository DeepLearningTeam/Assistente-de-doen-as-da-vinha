"""Catálogo, importação e verificação dos PDF do corpus."""
import argparse
import csv
import hashlib
import re
import shutil
import subprocess
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import httpx

from .apoio import ErroProjeto, RAIZ, agora, escrever_atomico, gravar_json, ler_json, sha256

CSV_CORPUS = RAIZ / "data/corpus.csv"
PASTA_PDF = RAIZ / "data/docs"
ESTADOS_INDICE = {"sim", "condicional"}


def ler_corpus():
    fontes = {}
    hashes = set()
    with CSV_CORPUS.open(encoding="utf-8-sig", newline="") as ficheiro:
        for fonte in csv.DictReader(ficheiro):
            doc = fonte["doc_id"].strip()
            digest = fonte["sha256"].strip().lower()
            if not re.fullmatch(r"D\d+", doc) or doc in fontes:
                raise ErroProjeto(f"Identificador ausente, inválido ou repetido no corpus: {doc!r}")
            if not re.fullmatch(r"[0-9a-f]{64}", digest) or digest in hashes:
                raise ErroProjeto(f"SHA-256 inválido ou repetido no corpus: {doc}")
            if fonte["indexar"] not in ESTADOS_INDICE | {"não"}:
                raise ErroProjeto(f"Valor inesperado na coluna indexar de {doc}.")
            fontes[doc] = {**fonte, "doc_id": doc, "sha256": digest}
            hashes.add(digest)
    return fontes


def selecionadas(fontes):
    return {
        doc: f for doc, f in fontes.items()
        if f["indexar"] in ESTADOS_INDICE
    }


def guardar_pdf(fonte, dados, origem):
    doc = fonte["doc_id"]
    if hashlib.sha256(dados).hexdigest() != fonte["sha256"]:
        raise ErroProjeto(f"{doc}: o PDF não corresponde ao SHA-256 de data/corpus.csv.")
    destino = PASTA_PDF / f"{doc}.pdf"
    escrever_atomico(destino, lambda f: f.write(dados))
    metadados = PASTA_PDF / "origem.json"
    origens = ler_json(metadados) if metadados.exists() else {}
    origens[doc] = {"origem": origem, "registado_em": agora(), "sha256": fonte["sha256"]}
    gravar_json(metadados, origens)


def importar_zip(caminho):
    """O hash, e não o nome no ZIP, determina o identificador do documento."""
    fontes = ler_corpus()
    por_hash = {f["sha256"]: f for f in fontes.values()}
    importados = set()
    with ZipFile(caminho) as arquivo:
        for membro in arquivo.infolist():
            if membro.is_dir() or not membro.filename.lower().endswith(".pdf"):
                continue
            dados = arquivo.read(membro)
            fonte = por_hash.get(hashlib.sha256(dados).hexdigest())
            if fonte is None:
                print(f"PDF sem correspondência no corpus: {membro.filename}")
                continue
            guardar_pdf(fonte, dados, f"ZIP/{Path(membro.filename).name}")
            doc = fonte["doc_id"]
            importados.add(doc)
            print(f"{doc}: importado ({fonte['indexar']})")
    print(f"{len(importados)} PDF importados.")
    verificar(fontes, exigir_todos=False)


def descarregar():
    """Alternativa para quem só tem o corpus.csv e precisa de obter os originais."""
    falhas = []
    with httpx.Client(follow_redirects=True, timeout=60) as cliente:
        for doc, fonte in selecionadas(ler_corpus()).items():
            destino = PASTA_PDF / f"{doc}.pdf"
            if destino.is_file() and sha256(destino) == fonte["sha256"]:
                print(f"{doc}: já disponível.")
                continue
            try:
                resposta = cliente.get(fonte["url"])
                resposta.raise_for_status()
                guardar_pdf(fonte, resposta.content, str(resposta.url))
                print(f"{doc}: descarregado e verificado.")
            except (httpx.HTTPError, ErroProjeto) as erro:
                print(f"{doc}: {erro}")
                falhas.append(doc)
    if falhas:
        raise ErroProjeto(f"Utilizar o ZIP do grupo para os documentos: {', '.join(falhas)}.")


def verificar(fontes, exigir_todos=True):
    problemas = []
    for doc, fonte in fontes.items():
        pdf = PASTA_PDF / f"{doc}.pdf"
        if not pdf.is_file():
            problemas.append(f"{doc} em falta")
        elif sha256(pdf) != fonte["sha256"]:
            problemas.append(f"{doc} com SHA-256 diferente")
    if problemas:
        msg = " | ".join(problemas)
        if exigir_todos:
            raise ErroProjeto(f"{msg}. Importa o ZIP com python -m src.corpus importar.")
        print(msg)
    else:
        print(f"SHA-256 confirmado para {len(fontes)} PDF.")


def escolher_ocr(opcao):
    if opcao == "off":
        return None
    executavel = shutil.which("tesseract")
    if executavel:
        langs = subprocess.run(
            [executavel, "--list-langs"], capture_output=True, text=True, timeout=15, check=False,
        )
        if "por" in langs.stdout.splitlines():
            return executavel
    if opcao == "por":
        raise ErroProjeto("Instalar o Tesseract com o idioma português (por) ou utilizar --ocr off.")
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="acao", required=True)
    importar = sub.add_parser("importar", help="Importar o ZIP original dos PDF, por hash.")
    importar.add_argument("zip", type=Path)
    sub.add_parser("descarregar", help="Descarregar os candidatos diretamente das fontes.")
    sub.add_parser("verificar", help="Confirmar os hashes dos documentos a indexar.")
    args = parser.parse_args()
    try:
        if args.acao == "importar":
            importar_zip(args.zip)
        elif args.acao == "descarregar":
            descarregar()
        else:
            verificar(selecionadas(ler_corpus()))
    except (ErroProjeto, OSError, BadZipFile) as erro:
        parser.exit(1, f"{erro}\n")


if __name__ == "__main__":
    main()
