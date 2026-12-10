"""Regressões da avaliação; sem pesos nem serviços remotos."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# Testes herdados da versão D: verificam o percurso por defeito. Sem âmbito (falha do modelo),
# a versão alinhada comporta-se como a D. O âmbito tem testes próprios em test_ambito.py.
_SEM_AMBITO = patch("src.rag.decidir_ambito", return_value=None)


def setUpModule():
    _SEM_AMBITO.start()


def tearDownModule():
    _SEM_AMBITO.stop()

from PIL import Image

from estudo import FICHEIRO_SPLITS, analise, avaliar, avaliar_recuperacao, metricas, preparar_cnn
from estudo.preparar_cnn import validar_manifesto
from src import apoio, indice, rag
from src.apoio import ErroProjeto, sha256
from src.config import carregar_config
from src.imagem import Visual


def item(chave="r1", **alteracoes):
    return {
        "chave": chave, "estado": "resposta", "fontes": [], "rag": False,
        "referencia": {"expected_action": "responder", "doc_id": "D02", "pagina_pdf": "6"},
        "latencia_s": 1, "top_k": 5, **alteracoes,
    }


class MetricasAvaliacao(unittest.TestCase):
    def test_correspondencia_de_fontes_usa_id_e_pagina(self):
        passagens = [
            {"doc_id": "D01", "pagina": 6, "score": 0.9},
            {"doc_id": "D02", "pagina": 5, "score": 0.8},
            {"doc_id": "D02", "pagina": 6, "score": 0.7},
        ]
        self.assertEqual(metricas.posicao_fonte(passagens, "D02"), (2, 0.8))
        self.assertEqual(metricas.posicao_fonte(passagens, "D02", {6}), (3, 0.7))
        self.assertEqual(metricas.posicao_fonte(passagens, "D02", {6}, tolerancia=1), (2, 0.8))
        self.assertEqual(metricas.posicao_fonte(passagens, "D03", {6}), (None, None))
        self.assertFalse(metricas.atingiu_pagina(item(recuperadas=passagens, top_k=2)))
        self.assertTrue(metricas.atingiu_pagina(item(recuperadas=passagens, top_k=3)))

    def test_calibracao_inclui_confianca_um_e_exclui_abstencoes(self):
        itens = [
            {"estado": "ok", "classe_ref": "esca", "visual": {"classe": "esca", "confianca": 1.0}},
            {"estado": "ok", "classe_ref": "esca", "visual": {"classe": "black_rot", "confianca": 0.8}},
            {"estado": "incerta", "classe_ref": "esca", "visual": {"classe": "esca", "confianca": 0.4}},
        ]
        bins = metricas.calibracao_imagem(itens)
        self.assertEqual(sum(b["n"] for b in bins), 2)
        self.assertEqual(bins[9]["acuracia"], 1)
        self.assertEqual(bins[8]["acuracia"], 0)
        ece = sum(b["n"] * abs(b["confianca_media"] - b["acuracia"]) for b in bins if b["n"]) / 2
        self.assertAlmostEqual(ece, 0.4)

    def test_bootstrap_visual_conserva_classe_rara_e_emparelha_imagens(self):
        cnn = [
            item(modo="cnn", seed=1, split="validacao", modelo="cnn-ensaio", imagem=imagem,
                 repeticao=repeticao, estado="ok", classe_ref=classe,
                 visual={"classe": classe, "confianca": 0.8})
            for imagem, classe, repeticao in (("z.jpg", "esca", 1), ("rara.jpg", "black_rot", 1),
                                              ("a.jpg", "esca", 1), ("rara.jpg", "black_rot", 2))
        ]
        vlm = [{**i, "modo": "vlm", "modelo": "vlm-ensaio"} for i in reversed(cnn)]
        with patch.object(metricas, "valores_imagem", wraps=metricas.valores_imagem) as calcular:
            metricas.tabela_imagem({"execucao": "ensaio"}, cnn + vlm, bootstrap=12)
        amostras = {"cnn": [], "vlm": []}
        for chamada in calcular.call_args_list:
            (amostra,) = chamada.args
            amostras[amostra[0]["modo"]].append(amostra)
        # A primeira chamada de cada modo calcula a métrica da amostra original.
        ids = {}
        for modo, (_, *sorteios) in amostras.items():
            self.assertEqual(len(sorteios), 12)
            ids[modo] = [[i["imagem"] for i in amostra] for amostra in sorteios]
            for amostra in sorteios:
                self.assertEqual(len(amostra), 4)
                self.assertEqual(sorted(i["repeticao"] for i in amostra if i["imagem"] == "rara.jpg"), [1, 2])
        self.assertEqual(ids["cnn"], ids["vlm"])

    def test_analise_exporta_erros_confiantes_e_abstencoes(self):
        itens = [{
            "modo": "cnn", "seed": 1, "imagem": f"foto{n}.png", "chave": f"i{n}",
            "estado": estado, "classe_ref": "esca", "visual": {"classe": classe, "confianca": confianca},
        } for n, (estado, classe, confianca) in enumerate([
            ("ok", "black_rot", 0.95), ("ok", "esca", 0.8), ("rejeitada", None, None),
        ])]
        with tempfile.TemporaryDirectory() as tmp, patch.object(analise, "carregar", return_value=(
            {"parametros": {"tipo": "imagem"}}, itens,
        )):
            analise.analisar("ensaio", Path(tmp))
            casos = metricas.csv_ler(Path(tmp) / "piores_casos.csv")
            self.assertEqual([c["chave"] for c in casos], ["i0", "i2"])
            self.assertEqual(sum(int(b["n"]) for b in metricas.csv_ler(Path(tmp) / "calibracao.csv")), 2)

    def test_mesma_acao_nao_implica_mesma_classe_nem_acordo_de_fontes_na_baseline(self):
        itens = [item("r1"), item("r2")]
        # A classe visual é igual, mas as respostas humanas identificam doenças diferentes.
        for i in itens:
            i["visual"] = {"classe": "esca"}
        anotacoes = {"Q1": [
            {"chave_resposta": "r1", "classe_resposta": "esca", "suportada": "N", "resposta_correta": ""},
            {"chave_resposta": "r2", "classe_resposta": "black_rot", "suportada": "N", "resposta_correta": ""},
        ]}
        valores, _ = metricas.pontuacoes_texto({"Q1": itens}, anotacoes, 5)
        self.assertEqual(metricas.taxa(valores["consistencia_acao"]), 1)
        self.assertEqual(metricas.taxa(valores["consistencia_classe"]), 0)
        self.assertNotIn("consistencia_fontes", valores)
        self.assertNotIn("cobertura_consistencia_fontes", valores)
        self.assertEqual(metricas.taxa(valores["fidelidade"]), 0)

    def test_consistencia_fontes_so_considera_pares_rag_de_respostas_citadas(self):
        d02, d03 = {"doc": "D02", "pagina": 6}, {"doc": "D03", "pagina": 1}
        itens = [
            item("r1", rag=True, fontes=[d02, d03]), item("r2", rag=True, fontes=[d03, d02]),
            item("r3", rag=True, fontes=[d02]), item("r4", rag=True, estado="recusa"),
            item("r5", rag=True, estado="erro_formato"),
        ]
        valores, _ = metricas.pontuacoes_texto({"Q1": itens}, {}, 5, fontes={})
        self.assertEqual(valores["consistencia_acao"], [(3, 6)])
        self.assertEqual(valores["consistencia_fontes"], [(1, 3)])
        self.assertEqual(valores["cobertura_consistencia_fontes"], [(3, 6)])

    def test_classe_nao_anotada_ou_sem_classe_nao_cria_acordo_artificial(self):
        itens = [item("r1"), item("r2")]
        valores, _ = metricas.pontuacoes_texto({"Q1": itens}, {}, 5)
        self.assertNotIn("consistencia_classe", valores)
        anotacoes = {"Q1": [
            {"chave_resposta": i["chave"], "classe_resposta": "sem_classe", "suportada": "", "resposta_correta": ""}
            for i in itens
        ]}
        valores, _ = metricas.pontuacoes_texto({"Q1": itens}, anotacoes, 5)
        self.assertNotIn("consistencia_classe", valores)
        self.assertEqual(metricas.taxa(valores["cobertura_anotacao_classe"]), 1)

    def test_classes_contraditorias_na_mesma_resposta_falham(self):
        linhas = [{"chave_resposta": "r1", "classe_resposta": c} for c in ("esca", "black_rot")]
        with self.assertRaisesRegex(ErroProjeto, "contraditória"):
            metricas.pontuacoes_texto({"Q1": [item()]}, {"Q1": linhas}, 5)

    def test_motivos_de_recusa_usam_todas_as_perguntas_no_denominador(self):
        grupos = {"Q1": [item(estado="recusa", motivo="documento_ausente")], "Q2": [item()]}
        valores, _ = metricas.pontuacoes_texto(grupos, {}, 5)
        self.assertEqual(metricas.taxa(valores["recusa_indevida"]), 0.5)
        self.assertEqual(metricas.taxa(valores["recusa_indevida_motivo_documento_ausente"]), 0.5)

    def test_recusas_por_tipo_separam_acoes_e_conservam_falhas_no_denominador(self):
        def caso(tipo, acao, estado):
            return item(estado=estado, referencia={
                "tipo": tipo, "expected_action": acao, "doc_id": "D02", "pagina_pdf": "6",
            })

        grupos = {
            "Q1": [caso("regulamentacao", "recusar", "recusa")],
            "Q2": [caso("sintomas", "recusar", estado) for estado in ("recusa", "resposta", "fora_tema")],
            "Q3": [caso("sintomas", "recusar", "erro_formato")],
            "Q4": [caso("tratamento", "recusar", "resposta")],
            "Q5": [caso("sintomas", "responder", estado) for estado in ("recusa", "resposta")],
        }
        valores, _ = metricas.pontuacoes_texto(grupos, {}, 5)
        self.assertAlmostEqual(metricas.taxa(valores["recusa_correta"]), 2 / 6)
        self.assertEqual(metricas.taxa(valores["recusa_correta_tipo_regulamentacao"]), 1)
        self.assertEqual(metricas.taxa(valores["recusa_correta_tipo_sintomas"]), 1 / 4)
        self.assertEqual(metricas.taxa(valores["recusa_correta_tipo_tratamento"]), 0)
        self.assertEqual(metricas.taxa(valores["recusa_indevida_tipo_sintomas"]), 1 / 2)

    def test_execucoes_antigas_sem_tipo_preservam_taxa_e_assinalam_tipo_ausente(self):
        valores, _ = metricas.pontuacoes_texto({"Q1": [item(estado="recusa")], "Q2": [item()]}, {}, 5)
        self.assertEqual(metricas.taxa(valores["recusa_indevida"]), 0.5)
        self.assertEqual(metricas.taxa(valores["recusa_indevida_tipo_nao_registado"]), 0.5)

    def test_hit_pagina_respeita_k(self):
        i = item(recuperadas=[{"doc": "D01", "pagina": 1}] * 5 + [{"doc": "D02", "pagina": 6}])
        self.assertFalse(metricas.atingiu_pagina(i))
        i["recuperadas"][0] = {"doc": "D02", "pagina": 6}
        self.assertTrue(metricas.atingiu_pagina(i))

    def test_anonacoes_antigas_sem_coluna_classe_continuam_validas(self):
        linhas = [{"chave_resposta": "r1", "suportada": "S", "resposta_correta": "S"}]
        valores, _ = metricas.pontuacoes_texto({"Q1": [item()]}, {"Q1": linhas}, 5)
        self.assertEqual(metricas.taxa(valores["fidelidade"]), 1)
        self.assertNotIn("consistencia_classe", valores)

    def test_cobertura_de_classe_conta_respostas_de_perguntas_sem_anotacoes(self):
        grupos = {"Q1": [item("anotada"), item("recusa", estado="recusa")], "Q2": [item("pendente")]}
        anotacoes = {"Q1": [{"chave_resposta": "anotada", "suportada": "", "resposta_correta": "",
                            "classe_resposta": "esca"}]}
        valores, _ = metricas.pontuacoes_texto(grupos, anotacoes, 5)
        self.assertEqual(valores["cobertura_anotacao_classe"], [(1, 1), (0, 1)])
        self.assertEqual(metricas.taxa(valores["cobertura_anotacao_classe"]), 0.5)

    def test_correcao_textual_conta_uma_vez_por_resposta(self):
        itens = [item("r1", texto="Resposta certa."), item("r2", texto="Resposta errada.")]
        linhas = [
            {"chave_resposta": chave, "suportada": "", "resposta_correta": decisao}
            for chave, decisao in (("r1", "S"), ("r1", "S"), ("r1", "S"), ("r2", "N"))
        ]
        valores, _ = metricas.pontuacoes_texto({"Q1": itens}, {"Q1": linhas}, 5)
        self.assertEqual(valores["correcao_humana"], [(1, 2)])

    def test_correcao_textual_exclui_linhas_sem_resposta_correspondente_ou_pendentes(self):
        grupos = {
            "Q1": [item("pendente", texto="Resposta por avaliar."),
                   item("recusa", estado="recusa"), item("erro", estado="erro_formato")],
            "Q2": [item("outra_pergunta", texto="Resposta a outra pergunta.")],
        }
        linhas = [
            {"chave_resposta": chave, "suportada": "", "resposta_correta": decisao}
            for chave, decisao in (("pendente", ""), ("recusa", "S"), ("erro", "N"),
                                   ("fora_da_execucao", "S"), ("outra_pergunta", "N"))
        ]
        valores, _ = metricas.pontuacoes_texto(grupos, {"Q1": linhas}, 5)
        self.assertNotIn("correcao_humana", valores)

    def test_correcao_textual_rejeita_decisoes_contraditorias_da_mesma_resposta(self):
        linhas = [
            {"chave_resposta": "r1", "suportada": "", "resposta_correta": decisao}
            for decisao in ("S", "N")
        ]
        with self.assertRaisesRegex(ErroProjeto, "r1"):
            metricas.pontuacoes_texto({"Q1": [item(texto="Resposta anotada.")]}, {"Q1": linhas}, 5)

    def test_resumo_textual_valida_linhas_do_consenso_e_dos_anotadores(self):
        manifesto = {"execucao": "ensaio", "parametros": {"temperaturas": [0], "split": "validacao"}}
        itens = [
            item(chave, modo="llm_cnn", modelo="ensaio", temperatura=0, split="validacao",
                 referencia={"id": "Q1", "expected_action": "responder"},
                 partes=[{"texto": "Texto com evidência.", "fontes": [], "trechos": []}])
            for chave in ("r1", "r2", "pendente")
        ]

        def linha(chave, parte, suporte, correcao, pergunta="Q1"):
            return {"id_afirmacao": f"{chave}:{parte}", "chave_resposta": chave, "id_pergunta": pergunta,
                    "condicao": "llm_cnn", "temperatura": 0, "afirmacao": "Texto com evidência.",
                    "suportada": suporte, "resposta_correta": correcao}

        certas = [linha("r1", "1-a", "S", "S"), linha("r1", "1:b", "S", "S"), linha("r2", "1", "N", "N")]
        certas[0].update(afirmacao="Afirmação dividida.", origem_sha256=metricas.assinatura_json(["ensaio", itens[0], 1]))
        certas[1]["afirmacao"] = "com evidência."
        invalidas = [linha("ausente", "1", "N", "N"), linha("r1", "99", "N", "N"), linha("r2", "1", "S", "S", "Q2"),
                     {**certas[0], "temperatura": 0.7, "suportada": "N"},
                     {**linha("r1", "1", "N", "N"), "afirmacao": "Texto de uma resposta antiga."},
                     {**linha("r1", "1-antiga", "N", "N"),
                      "origem_sha256": metricas.assinatura_json(["outra-execucao", itens[0], 1])}]
        anotador_1 = [certas[0], {**certas[1], "suportada": "N"}, certas[2], *invalidas]
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            for nome, linhas in (("consenso", certas + invalidas), ("anotador_1", anotador_1),
                                ("anotador_2", certas + invalidas)):
                metricas.csv_gravar(pasta / f"ensaio/{nome}.csv", metricas.COLUNAS_ANOTACAO, linhas)
            tabela = metricas.tabela_texto(manifesto, itens, 10, pasta)
        valores = {r["metrica"]: r for r in tabela}
        self.assertAlmostEqual(valores["fidelidade"]["valor"], 2 / 3)
        self.assertEqual(valores["correcao_humana"]["valor"], 0.5)
        self.assertEqual(valores["cobertura_fidelidade"]["valor"], 3 / 4)
        self.assertEqual(valores["cobertura_fidelidade"]["n_unidades"], 4)
        self.assertEqual(valores["n_anotadas_fidelidade"]["valor"], 3)
        self.assertEqual(valores["cobertura_correcao_humana"]["valor"], 2 / 3)
        self.assertEqual(valores["cobertura_correcao_humana"]["n_unidades"], 3)
        self.assertEqual(valores["n_anotadas_correcao_humana"]["valor"], 2)
        self.assertAlmostEqual(valores["kappa_cohen"]["valor"], 0.4)
        self.assertEqual(valores["kappa_cohen"]["n_unidades"], 3)


class PassagemFonte(unittest.TestCase):
    def setUp(self):
        self.pergunta = {"id": "Q1", "pergunta": "Por onde entra o fungo?", "passagem_ref": "Entrada por feridas.",
                         "resposta_ref": "Entra por feridas de poda.", "expected_action": "responder",
                         "doc_id": "D02", "pagina_pdf": "6", "split": "validacao",
                         "tipo": "biologia"}
        self.texto = "O fungo entra por feridas recentes, incluindo feridas de poda."

    def fonte(self, **alteracoes):
        return {"id_pergunta": "Q1", "pergunta": self.pergunta["pergunta"], "criterio_evidencia": "Entrada por feridas.",
                "doc_id": "D02", "pagina_pdf": "6", "passagem_id": "origem",
                "texto_passagem": self.texto, "passagem_sha256": metricas.hash_passagem(self.texto),
                "evidencia": "entra por feridas recentes, incluindo feridas de poda", **alteracoes}

    def carregar(self, linhas, colunas=metricas.COLUNAS_FONTES):
        with tempfile.TemporaryDirectory() as tmp:
            caminho = Path(tmp) / "fontes.csv"
            metricas.csv_gravar(caminho, colunas, linhas)
            return metricas.carregar_fontes(caminho)

    def test_pagina_certa_com_passagem_errada_nao_acerta_passagem(self):
        fontes = self.carregar([self.fonte()])
        errada = {"doc": "D02", "pagina": 6, "id": "origem", "texto": "Esta página inclui várias doenças da madeira."}
        i = item(rag=True, referencia=self.pergunta, recuperadas=[errada])
        self.assertTrue(metricas.atingiu_pagina(i))
        self.assertEqual(metricas.posicao_passagem([errada], self.pergunta, fontes), (True, None))
        valores, _ = metricas.pontuacoes_texto({"Q1": [i]}, {}, 5, fontes)
        self.assertEqual(metricas.taxa(valores["recall_pagina@5"]), 1)
        self.assertEqual(metricas.taxa(valores["recall_passagem@5"]), 0)
        self.assertEqual(metricas.taxa(valores["cobertura_recall_passagem@5"]), 1)

    def test_erro_formato_na_geracao_preserva_acertos_de_recuperacao(self):
        pergunta = self.pergunta["pergunta"]
        passagem = {"doc": "D02", "pagina": 6, "texto": self.texto, "similaridade": 0.9,
                    "titulo": "Ensaio", "data": "2020", "contexto": ""}
        json_incompleto = '{"resposta": ['
        dados = item(rag=True, referencia=self.pergunta, tipo="texto", split="validacao",
                     modo="llm_cnn_rag", modelo="simulado", temperatura=0, seed=42)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(rag, "recuperar", return_value=[passagem]) as pesquisar, \
                patch("src.modelos.cliente_chat") as cliente:
            cliente.return_value.bind.return_value.invoke.side_effect = [
                SimpleNamespace(content=json_incompleto),
            ]
            pasta = Path(tmp)
            avaliar.gravar_item(pasta, "falha_geracao", dados,
                                lambda: rag.responder(pergunta, dados["modo"], registar=True).model_dump())
            depois = apoio.ler_json(pasta / "itens/falha_geracao.json")
        pesquisar.assert_called_once()
        self.assertEqual(depois["estado"], "erro_formato")
        self.assertEqual(depois["etapa_erro"], "geracao")
        self.assertEqual(depois["recuperadas"], [passagem])
        self.assertEqual(depois["chamadas"][-1]["saida_modelo"], json_incompleto)
        valores, _ = metricas.pontuacoes_texto({"Q1": [depois]}, {}, 5, self.carregar([self.fonte()]))
        for unidade in ("pagina", "passagem"):
            self.assertEqual(metricas.taxa(valores[f"recall_{unidade}@5"]), 1)
            self.assertEqual(metricas.taxa(valores[f"cobertura_recall_{unidade}@5"]), 1)

    def test_recall_distingue_pesquisa_vazia_omitida_e_sem_registo(self):
        dados = item(rag=True, referencia=self.pergunta, tipo="texto", split="validacao",
                     modo="llm_cnn_rag", modelo="simulado", temperatura=0, seed=42, data="")
        casos = [
            ({**dados, "estado": "recusa", "motivo": "similaridade", "recuperadas": []}, "registada", 0),
            ({**dados, "estado": "recusa", "motivo": "documento_ausente", "recuperadas": []}, "omitida", None),
            ({**dados, "estado": "erro_formato"}, "desconhecida", None),
        ]
        manifesto = {"execucao": "ensaio", "parametros": {"commit": "simulado"}}
        for registo, estado, acerto in casos:
            linhas = {r["metrica"]: r["valor"] for r in metricas.resultados_item(manifesto, registo)}
            self.assertEqual(linhas["estado_pesquisa"], estado)
            self.assertEqual(linhas["hit_pagina@5"], acerto)
        valores, _ = metricas.pontuacoes_texto({"Q1": [r for r, _, _ in casos]}, {}, 5, self.carregar([self.fonte()]))
        for unidade in ("pagina", "passagem"):
            self.assertEqual(metricas.taxa(valores[f"recall_{unidade}@5"]), 0)
            self.assertEqual(metricas.taxa(valores[f"cobertura_recall_{unidade}@5"]), 1 / 3)

    def test_referencias_antigas_equivalentes_respeitam_o_estado(self):
        texto = "As feridas de poda recentes permitem a entrada do fungo."
        equivalente = self.fonte(doc_id="D03", pagina_pdf="9", texto_passagem=texto,
                                 passagem_sha256=metricas.hash_passagem(texto), evidencia=texto)
        passagem = {"doc_id": "D03", "pagina": 9, "texto": texto, "id": "outro-id"}
        colunas_antigas = (*metricas.COLUNAS_FONTES, "estado_validacao")
        for estado, rank in (("validada", 1), ("pendente_validacao_humana", None), ("rejeitada", None)):
            with self.subTest(estado=estado):
                fontes = self.carregar([
                    self.fonte(estado_validacao="validada"), {**equivalente, "estado_validacao": estado},
                ], colunas_antigas)
                self.assertEqual(metricas.posicao_passagem([passagem], self.pergunta, fontes), (True, rank))

    def test_texto_com_espacos_equivalentes_e_documento_pagina_obrigatorios(self):
        fontes = self.carregar([self.fonte()])
        passagem = {"doc": "D02", "pagina": 6, "texto": self.texto.replace(" ", "\n  "), "id": "outro-id"}
        self.assertEqual(metricas.posicao_passagem([passagem], self.pergunta, fontes), (True, 1))
        for campo, valor in (("doc", "D03"), ("pagina", 7)):
            with self.subTest(campo=campo):
                self.assertEqual(metricas.posicao_passagem([{**passagem, campo: valor}], self.pergunta, fontes), (True, None))

    def test_passagem_certa_fora_das_cinco_nao_conta(self):
        fontes = self.carregar([self.fonte()])
        certa = {"doc": "D02", "pagina": 6, "texto": self.texto}
        i = item(rag=True, referencia=self.pergunta, recuperadas=[{**certa, "texto": "Outro trecho."}] * 5 + [certa])
        valores, _ = metricas.pontuacoes_texto({"Q1": [i]}, {}, 5, fontes)
        self.assertEqual(metricas.taxa(valores["recall_passagem@5"]), 0)
        i["recuperadas"][4] = certa
        valores, _ = metricas.pontuacoes_texto({"Q1": [i]}, {}, 5, fontes)
        self.assertEqual(metricas.taxa(valores["recall_passagem@5"]), 1)

    def test_pendentes_e_perguntas_alteradas_nao_sao_avaliaveis(self):
        for linhas in ([], [self.fonte(evidencia="")], [self.fonte(pergunta="Uma pergunta antiga.")],
                       [self.fonte(criterio_evidencia="Critério antigo.")]):
            with self.subTest(linhas=linhas):
                fontes = self.carregar(linhas)
                i = item(rag=True, referencia=self.pergunta, recuperadas=[])
                self.assertEqual(metricas.posicao_passagem([], self.pergunta, fontes), (None, None))
                valores, _ = metricas.pontuacoes_texto({"Q1": [i]}, {}, 5, fontes)
                self.assertNotIn("recall_passagem@5", valores)
                self.assertEqual(metricas.taxa(valores["cobertura_recall_passagem@5"]), 0)

    def test_cobertura_exclui_pendentes_do_denominador_do_recall(self):
        outra = {**self.pergunta, "id": "Q2"}
        pendente = {**self.pergunta, "id": "Q3"}
        fontes = self.carregar([self.fonte(), self.fonte(id_pergunta="Q2")])
        itens = [item("r1", rag=True, referencia=self.pergunta, recuperadas=[{"doc_id": "D02", "pagina": 6, "texto": self.texto}]),
                 item("r2", rag=True, referencia=outra, recuperadas=[]),
                 item("r3", rag=True, referencia=pendente, recuperadas=[])]
        valores, _ = metricas.pontuacoes_texto({i["referencia"]["id"]: [i] for i in itens}, {}, 5, fontes)
        self.assertEqual(metricas.taxa(valores["recall_passagem@5"]), 1 / 2)
        self.assertEqual(metricas.taxa(valores["cobertura_recall_passagem@5"]), 2 / 3)
        # Sem recuperação, esta métrica não é atribuída à baseline.
        valores, _ = metricas.pontuacoes_texto({"Q1": [item(referencia=self.pergunta)]}, {}, 5, fontes)
        self.assertNotIn("recall_passagem@5", valores)
        self.assertNotIn("cobertura_recall_passagem@5", valores)
        with patch.object(metricas, "carregar_fontes", side_effect=AssertionError("Referências chamadas na baseline")):
            metricas.pontuacoes_texto({"Q1": [item(referencia=self.pergunta)]}, {}, 5)

    def test_validacao_exige_evidencia_literal_e_conteudo_coerente(self):
        for alteracoes in ({"evidencia": "Evidência ausente do texto."},
                           {"texto_passagem": "Texto alterado."}, {"pagina_pdf": "0"}):
            with self.subTest(alteracoes=alteracoes), self.assertRaises(ErroProjeto):
                self.carregar([self.fonte(**alteracoes)])

    def test_preparacao_le_indice_sem_modelos_e_preserva_ficheiro_existente(self):
        perguntas = [self.pergunta, {**self.pergunta, "id": "Q2", "pagina_pdf": "8"},
                     {**self.pergunta, "id": "Q3", "split": "teste"},
                     {**self.pergunta, "id": "Q4", "expected_action": "recusar"}]
        ponto = SimpleNamespace(id="id-real", payload={"doc_id": "D02", "pagina": 6, "texto": self.texto})
        with tempfile.TemporaryDirectory() as tmp, patch.object(avaliar, "ler_perguntas", return_value=perguntas), \
                patch.object(indice, "descrever_colecao", return_value={"colecao": "ensaio"}), \
                patch.object(indice, "obter_cliente") as obter, \
                patch.object(indice, "obter_modelo_bge", side_effect=AssertionError("Embeddings chamados")):
            obter.return_value.scroll.side_effect = [([ponto], 10), ([], None)]
            destino = Path(tmp) / "fontes.csv"
            metricas.preparar_fontes(destino, "validacao")
            linhas = metricas.csv_ler(destino)
            self.assertEqual({r["id_pergunta"] for r in linhas}, {"Q1", "Q2"})
            self.assertTrue(all(not r["evidencia"] for r in linhas))
            self.assertEqual(linhas[0]["texto_passagem"], self.texto)
            self.assertEqual(linhas[1]["texto_passagem"], "")
            self.assertEqual(obter.return_value.scroll.call_count, 2)
            self.assertTrue(all(c.kwargs["with_vectors"] is False for c in obter.return_value.scroll.call_args_list))
            self.assertEqual(metricas.carregar_fontes(destino), {})
            anterior = destino.read_bytes()
            with self.assertRaisesRegex(ErroProjeto, "preservado"):
                metricas.preparar_fontes(destino, "validacao")
            self.assertEqual(destino.read_bytes(), anterior)

    def test_tabela_exporta_recall_vazio_com_cobertura_zero(self):
        manifesto = {"execucao": "ensaio", "parametros": {"temperaturas": [0], "split": "validacao"}}
        i = item(rag=True, referencia=self.pergunta, recuperadas=[], split="validacao", modelo="simulado",
                 modo="llm_cnn_rag", temperatura=0)
        with tempfile.TemporaryDirectory() as tmp, patch.object(metricas, "carregar_fontes", return_value={}):
            pasta = Path(tmp)
            tabela = metricas.tabela_texto(manifesto, [i], 10, pasta)
            metricas.csv_gravar(pasta / "tabela.csv", metricas.COLUNAS_TABELA, tabela)
            tabela = {r["metrica"]: r for r in metricas.csv_ler(pasta / "tabela.csv")}
        self.assertEqual(tabela["recall_passagem@5"]["valor"], "")
        self.assertEqual(tabela["recall_passagem@5"]["n_unidades"], "0")
        self.assertEqual(tabela["cobertura_recall_passagem@5"]["valor"], "0.0")
        self.assertEqual(tabela["recall_pagina@5"]["valor"], "0.0")

    def test_avaliador_recuperacao_separa_pagina_passagem_e_pendencias(self):
        for fontes, esperado in ((self.carregar([self.fonte()]), "0"), ({}, "")):
            with self.subTest(esperado=esperado), tempfile.TemporaryDirectory() as tmp:
                destino = Path(tmp) / "recall.csv"
                errada = {"doc_id": "D02", "pagina": 6, "texto": "Trecho sem a evidência.", "score": 0.9,
                          "nome_documento": "D02.pdf"}
                with patch("sys.argv", ["recuperacao", "--reranker", "--saida", str(destino)]), \
                        patch.object(avaliar_recuperacao, "carregar_perguntas", return_value=[self.pergunta]), \
                        patch.object(avaliar_recuperacao, "obter_cliente"), \
                        patch.object(avaliar_recuperacao, "descrever_colecao", return_value={"documentos": ["D02"]}), \
                        patch.object(avaliar_recuperacao, "carregar_fontes", return_value=fontes), \
                        patch.object(avaliar_recuperacao, "pesquisar_query_qdrant", return_value=[errada]) as buscar:
                    avaliar_recuperacao.main()
                linha = metricas.csv_ler(destino)[0]
                self.assertEqual(linha["rank_pág ±0"], "1")
                self.assertEqual(linha["hit_passagem"], esperado)
                self.assertEqual(buscar.call_args.args[0], self.pergunta["pergunta"])


class DoencaNaResposta(unittest.TestCase):
    def test_anotacao_antiga_exige_hash_da_fotografia_e_pergunta(self):
        pergunta = "Que doença é esta?"
        resposta = item(imagem_sha256="foto", pergunta=pergunta, partes=[{"texto": "A hipótese é esca."}])
        linha = {"id_afirmacao": "r1:1", "chave_resposta": "r1", "afirmacao": "A hipótese é esca.",
                 "imagem_sha256": "foto", "pergunta": pergunta}
        self.assertEqual(metricas.filtrar_anotacoes([linha], [resposta], "resposta_imagem", "ensaio"), [linha])
        for campo, valor in (("imagem_sha256", ""), ("imagem_sha256", "outra-foto"),
                             ("pergunta", ""), ("pergunta", "Quando podar?")):
            with self.subTest(campo=campo, valor=valor):
                antiga = {**linha, campo: valor}
                self.assertEqual(metricas.filtrar_anotacoes([antiga], [resposta], "resposta_imagem", "ensaio"), [])

    def test_nota_visual_atual_e_legada_nao_entram_na_anotacao_nem_no_resumo(self):
        notas = (
            {"texto": "Nota automática.", "origem": "nota_visual"},
            {"texto": "Hipótese visual: Podridão-negra (black rot). A fotografia, por si só, não confirma o diagnóstico."},
            {"texto": "A análise visual é inconclusiva; não permite identificar a doença com segurança."},
        )
        manifesto = {"execucao": "ensaio", "parametros": {
            "tipo": "resposta_imagem", "configuracoes": {"vlm": carregar_config("vlm").model_dump()},
        }}
        itens = [
            item(str(n), referencia=None, modo="vlm", pergunta="Que doença é esta?", imagem_sha256="foto",
                 visual={"motor": "VLM", "classe": "black_rot", "estado": "incerta" if n == 2 else "ok"}, partes=[
                     {"fontes": [], "trechos": [], **nota},
                     {"texto": "Os sinais sugerem esca.", "fontes": ["D02:6"], "trechos": ["trecho"]},
                 ])
            for n, nota in enumerate(notas)
        ]
        with tempfile.TemporaryDirectory() as tmp, patch.object(metricas, "carregar", return_value=(manifesto, itens)), \
                patch.object(metricas, "ler_json", return_value={"imagens": [
                    {"sha256": "foto", "classe": "esca", "splits": {"1": "validacao"}},
                ]}):
            pasta = Path(tmp)
            metricas.preparar_anotacao("ensaio", pasta)
            caminho = pasta / "ensaio/consenso.csv"
            linhas = metricas.csv_ler(caminho)
            self.assertEqual([r["id_afirmacao"] for r in linhas], ["0:2", "1:2", "2:2"])
            self.assertTrue(all(r["afirmacao"] == "Os sinais sugerem esca." for r in linhas))
            self.assertTrue(all(len(r["origem_sha256"]) == 64 for r in linhas))
            for linha in list(linhas):
                linha.update(classe_resposta="esca", pedido_identificacao="S")
                if linha["chave_resposta"] != "2":
                    linha.update(suportada="S", resposta_correta="S")
                # Uma folha antiga pode conter marcações também na nota automática.
                linhas.append({**linha, "id_afirmacao": f"{linha['chave_resposta']}:1-a", "suportada": "N",
                               "resposta_correta": "N", "classe_resposta": "black_rot", "pedido_identificacao": "N"})
            metricas.csv_gravar(caminho, metricas.COLUNAS_ANOTACAO, linhas)
            tabela = metricas.tabela_respostas_imagem(manifesto, itens, pasta)
        valores = {r["metrica"]: (r["valor"], r["n_unidades"]) for r in tabela}
        self.assertEqual(valores["acuracia_doenca_resposta"], (1, 3))
        for nome in ("fidelidade", "correcao_humana"):
            self.assertEqual(valores[nome], (1, 2))
            self.assertEqual(valores[f"cobertura_{nome}"], (2 / 3, 3))
            self.assertEqual(valores[f"n_anotadas_{nome}"], (2, 3))

    def test_conta_por_resposta_e_publica_cobertura_e_exclusoes(self):
        casos = [
            ("resposta", "S", "esca", "conhecida"),
            ("resposta", "S", "black_rot", "conhecida"),
            ("resposta", "S", "sem_classe", "conhecida"),
            ("resposta", "S", "indeterminada", "conhecida"),
            ("recusa", "S", "esca", "conhecida"),
            ("imagem_rejeitada", "S", "", "conhecida"),
            ("resposta", "S", "", "conhecida"),
            ("resposta", "S", "esca", "desconhecida"),
            ("resposta", "N", "esca", "conhecida"),
            ("resposta", "", "esca", "conhecida"),
            ("erro_formato", "S", "", "conhecida"),
            ("imagem_rejeitada", "S", "", "imagem-outro"),
        ]
        itens, linhas = [], []
        for n, (estado, pedido, classe, resumo) in enumerate(casos):
            itens.append(item(str(n), estado=estado, imagem_sha256=resumo,
                              visual={"classe": "black_rot" if n == 0 else "esca"}))
            linhas.append({"chave_resposta": str(n), "pedido_identificacao": pedido, "classe_resposta": classe})
        # Duas afirmações da mesma resposta não duplicam a unidade avaliada.
        linhas.extend([dict(linhas[0]), {"chave_resposta": "0"}])
        valores = metricas.pontuacoes_doenca_resposta(itens, linhas, {"conhecida": "esca", "imagem-outro": "outro"})
        self.assertEqual(valores["acuracia_doenca_resposta"], (1 / 7, 7))
        self.assertEqual(valores["cobertura_acuracia_doenca_resposta"], (7 / 9, 9))
        self.assertEqual(valores["cobertura_pedido_identificacao"], (10 / 11, 11))
        esperadas = {"acertos": 1, "erros": 1, "recusas": 2, "sem_identificacao": 2, "falhas": 1,
                     "anotacoes_pendentes": 1, "sem_referencia": 1, "pedidos_pendentes": 1, "fora_identificacao": 1,
                     "fora_populacao": 1}
        for nome, n in esperadas.items():
            self.assertEqual(valores[f"doenca_resposta_n_{nome}"], (n, 12))

    def test_folhas_antigas_e_pendentes_nao_produzem_acuracia_ficticia(self):
        for linhas in ([], [{"chave_resposta": "r1", "classe_resposta": "esca"}],
                       [{"chave_resposta": "r1", "pedido_identificacao": None, "classe_resposta": None}]):
            with self.subTest(linhas=linhas):
                valores = metricas.pontuacoes_doenca_resposta(
                    [item(imagem_sha256="foto")], linhas, {"foto": "esca"},
                )
                self.assertEqual(valores["acuracia_doenca_resposta"], (None, 0))
                self.assertEqual(valores["cobertura_acuracia_doenca_resposta"], (None, 0))
                self.assertEqual(valores["cobertura_pedido_identificacao"], (0, 1))
        valores = metricas.pontuacoes_doenca_resposta([item(imagem_sha256="foto")], [
            {"chave_resposta": "r1", "pedido_identificacao": "S"},
        ], {"foto": "esca"})
        self.assertEqual(valores["acuracia_doenca_resposta"], (None, 0))
        self.assertEqual(valores["cobertura_acuracia_doenca_resposta"], (0, 1))

    def test_saudavel_acerta_e_listas_ou_outras_doencas_nao_acertam_por_inclusao(self):
        for classe, esperado in ((" Saudavel ", 1), ("esca;saudavel", 0), ("mildio", 0)):
            with self.subTest(classe=classe):
                valores = metricas.pontuacoes_doenca_resposta([item(imagem_sha256="foto")], [
                    {"chave_resposta": "r1", "pedido_identificacao": "S", "classe_resposta": classe},
                ], {"foto": "saudavel"})
                self.assertEqual(valores["acuracia_doenca_resposta"], (esperado, 1))

    def test_contradicoes_e_marcacao_de_pedido_invalida_sao_recusadas(self):
        for campo, valores in (("classe_resposta", ("esca", "black_rot")), ("pedido_identificacao", ("S", "N"))):
            with self.subTest(campo=campo), self.assertRaisesRegex(ErroProjeto, "contraditório"):
                metricas.pontuacoes_doenca_resposta([item()], [
                    {"chave_resposta": "r1", campo: v} for v in valores
                ], {})
        with self.assertRaisesRegex(ErroProjeto, "exige S, N"):
            metricas.pontuacoes_doenca_resposta([item()], [
                {"chave_resposta": "r1", "pedido_identificacao": "talvez"},
            ], {})

    def test_pedido_de_identificacao_e_partilhado_entre_modos_da_mesma_foto(self):
        modos = ("llm_cnn", "vlm")
        manifesto = {"execucao": "ensaio", "parametros": {
            "configuracoes": {modo: carregar_config(modo).model_dump() for modo in modos},
        }}
        itens = [
            item("llm_cnn", modo="llm_cnn", imagem_sha256="foto", pergunta="Que doença é esta?",
                 partes=[{"texto": "A hipótese é esca."}]),
            item("vlm", modo="vlm", imagem_sha256="foto", pergunta="Que doença é esta?",
                 estado="recusa", texto="Evidência insuficiente."),
        ]
        linhas = [{"id_afirmacao": "llm_cnn:1", "chave_resposta": "llm_cnn", "pedido_identificacao": "S",
                   "afirmacao": "A hipótese é esca.", "classe_resposta": "esca",
                   "imagem_sha256": "foto", "pergunta": "Que doença é esta?"}]
        dados_imagem = ({"foto": "esca"}, {"foto": "validacao"})
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            consenso = pasta / "ensaio/consenso.csv"
            metricas.csv_gravar(consenso, metricas.COLUNAS_ANOTACAO, linhas)
            tabela = metricas.tabela_respostas_imagem(manifesto, itens, pasta, dados_imagem)
            valores = {r["condicao"]: (r["valor"], r["n_unidades"]) for r in tabela
                       if r["metrica"] == "acuracia_doenca_resposta"}
            self.assertEqual(valores, {"llm_cnn": (1, 1), "vlm": (0, 1)})

            linhas.append({"id_afirmacao": "vlm:1", "chave_resposta": "vlm", "pedido_identificacao": "N",
                           "afirmacao": "Evidência insuficiente.",
                           "imagem_sha256": "foto", "pergunta": "Que doença é esta?"})
            metricas.csv_gravar(consenso, metricas.COLUNAS_ANOTACAO, linhas)
            with self.assertRaisesRegex(ErroProjeto, "mesmo par fotografia/pergunta"):
                metricas.tabela_respostas_imagem(manifesto, itens, pasta, dados_imagem)

    def test_referencia_exige_hash_conhecido_e_preserva_as_metricas_anteriores(self):
        manifesto = {"execucao": "ensaio", "parametros": {"configuracoes": {"vlm": {"vlm_modelo": "simulado"}}}}
        itens = [item("certa", modo="vlm", imagem_sha256="hash-conhecido", visual={"classe": "black_rot"}),
                 item("externa", modo="vlm", imagem_sha256="hash-externo", imagem="Esca_0.jpg"),
                 item("sem_hash", modo="vlm", imagem_sha256=None)]
        for i in itens:
            i["partes"] = [{"texto": "A hipótese é esca.", "fontes": [], "trechos": []}]
        linhas = [{"id_afirmacao": f"{i['chave']}:1", "chave_resposta": i["chave"],
                   "pedido_identificacao": "S", "classe_resposta": "esca",
                   "suportada": "S", "resposta_correta": "N", "afirmacao": "A hipótese é esca.",
                   "origem_sha256": metricas.assinatura_json(["ensaio", i, 1])} for i in itens]
        linhas.append({**linhas[0], "imagem_sha256": "outra-foto", "suportada": "N", "classe_resposta": "black_rot"})
        with tempfile.TemporaryDirectory() as tmp, patch.object(metricas, "ler_json", return_value={"imagens": [
            {"sha256": "hash-conhecido", "classe": "esca"}, {"sha256": None, "classe": "esca"},
        ]}):
            pasta = Path(tmp)
            metricas.csv_gravar(pasta / "ensaio/consenso.csv", metricas.COLUNAS_ANOTACAO, linhas)
            tabela = metricas.tabela_respostas_imagem(manifesto, itens, pasta)
        valores = {r["metrica"]: r["valor"] for r in tabela}
        self.assertEqual(valores["acuracia_doenca_resposta"], 1)
        self.assertEqual(valores["cobertura_acuracia_doenca_resposta"], 1 / 3)
        self.assertEqual(valores["doenca_resposta_n_sem_referencia"], 2)
        self.assertEqual(valores["fidelidade"], 1)
        self.assertEqual(valores["correcao_humana"], 0)
        self.assertEqual(valores["latencia_media_s"], 1)
        self.assertEqual(valores["proporcao_recusas"], 0)

    def test_manifesto_com_classes_contraditorias_para_o_mesmo_hash_falha(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(metricas, "ler_json", return_value={"imagens": [
            {"sha256": "igual", "classe": "esca"}, {"sha256": "igual", "classe": "black_rot"},
        ]}), self.assertRaisesRegex(ErroProjeto, "classes contraditórias"):
            metricas.tabela_respostas_imagem({"execucao": "ensaio"}, [], Path(tmp))

    def test_exporta_acuracia_pelos_quatro_modos_com_referencia_do_manifesto(self):
        # Só metadados de validação: não executa modelos nem produz resultados científicos.
        referencia = next(i for i in apoio.ler_json(FICHEIRO_SPLITS)["imagens"]
                          if i["splits"]["1"] == "validacao" and i["sha256"])
        modos = ("llm_cnn", "llm_cnn_rag", "vlm", "vlm_rag")
        manifesto = {"execucao": "ensaio", "parametros": {
            "tipo": "resposta_imagem", "configuracoes": {m: carregar_config(m).model_dump() for m in modos},
        }}
        pergunta = "Que doença é esta?"
        itens = [item(m, modo=m, imagem_sha256=referencia["sha256"], pergunta=pergunta,
                      partes=[{"texto": "Ensaio."}]) for m in modos]
        linhas = [{"id_afirmacao": f"{m}:1", "chave_resposta": m, "pedido_identificacao": "S",
                   "classe_resposta": referencia["classe"], "afirmacao": "Ensaio.",
                   "imagem_sha256": referencia["sha256"], "pergunta": pergunta} for m in modos]
        with tempfile.TemporaryDirectory() as tmp:
            raiz = Path(tmp)
            metricas.csv_gravar(raiz / "anotacoes/ensaio/consenso.csv", metricas.COLUNAS_ANOTACAO, linhas)
            with patch.object(metricas, "PASTA_ANOTACOES", raiz / "anotacoes"), \
                    patch.object(metricas, "carregar", return_value=(manifesto, itens)):
                metricas.resumir(["ensaio"], raiz / "resultados", 10)
            tabela = metricas.csv_ler(raiz / "resultados/tabelas/respostas_imagem.csv")
        acuracias = [r for r in tabela if r["metrica"] == "acuracia_doenca_resposta"]
        self.assertEqual({r["condicao"] for r in acuracias}, set(modos))
        self.assertTrue(all(float(r["valor"]) == 1 and r["n_unidades"] == "1" for r in acuracias))

    def test_exporta_kappa_das_afirmacoes_com_fotografia_e_hashes_das_tres_folhas(self):
        manifesto = {"execucao": "ensaio", "parametros": {
            "tipo": "resposta_imagem", "configuracoes": {"vlm": {"vlm_modelo": "simulado"}},
        }}
        pergunta = "Que doença é esta?"
        itens = [
            item(modo="vlm", referencia=None, imagem_sha256="foto", pergunta=pergunta, partes=[
                {"texto": "Nota automática.", "origem": "nota_visual", "fontes": [], "trechos": []},
                *[{"texto": frase, "fontes": [], "trechos": []} for frase in ("Sinais de esca.", "Frase 2.", "Frase 3.")],
            ]),
            item("recusa", modo="vlm", referencia=None, imagem_sha256="foto", pergunta=pergunta, estado="recusa"),
        ]
        with tempfile.TemporaryDirectory() as tmp, patch.object(metricas, "carregar", return_value=(manifesto, itens)), \
                patch.object(metricas, "referencias_respostas_imagem", return_value=({}, {})):
            raiz = Path(tmp)
            pasta_anotacoes = raiz / "anotacoes"
            metricas.preparar_anotacao("ensaio", pasta_anotacoes)
            pasta = pasta_anotacoes / "ensaio"
            for folha, suportes in zip(metricas.FOLHAS_ANOTACAO[:2], ("SSN", "SNN")):
                linhas = metricas.csv_ler(pasta / folha)
                for linha, suporte in zip(linhas, suportes + "S"):
                    linha["suportada"] = suporte
                linhas.extend((
                    {**linhas[0], "id_afirmacao": "r1:1", "suportada": "S",
                     "origem_sha256": metricas.assinatura_json(["ensaio", itens[0], 1])},
                    {**linhas[0], "id_afirmacao": "r1:2-a", "origem_sha256": "",
                     "imagem_sha256": "outra-foto", "suportada": "S"},
                ))
                metricas.csv_gravar(pasta / folha, metricas.COLUNAS_ANOTACAO, linhas)
            destino = raiz / "resultados"
            with patch.object(metricas, "PASTA_ANOTACOES", pasta_anotacoes):
                metricas.resumir(["ensaio"], destino, 10)
            tabela = metricas.csv_ler(destino / "tabelas/respostas_imagem.csv")
            concordancia, = [r for r in tabela if r["metrica"] == "kappa_cohen"]
            self.assertAlmostEqual(float(concordancia["valor"]), 0.4)
            self.assertEqual(concordancia["n_unidades"], "3")
            self.assertNotIn("fidelidade", {r["metrica"] for r in tabela})
            hashes = apoio.ler_json(destino / "exportacao.json")["ficheiros_sha256"]
            for folha in metricas.FOLHAS_ANOTACAO:
                self.assertEqual(hashes[(pasta / folha).as_posix()], sha256(pasta / folha))

    def test_resumo_conjunto_agrega_contagens_e_mantem_splits_separados(self):
        modos = ("llm_cnn", "llm_cnn_rag", "vlm", "vlm_rag")
        configuracoes = {modo: carregar_config(modo).model_dump() for modo in modos}
        casos = (("validacao", "esca"), ("validacao", "black_rot"), ("validacao", ""), ("teste", "esca"))
        execucoes, imagens = {}, []
        with tempfile.TemporaryDirectory() as tmp:
            raiz = Path(tmp)
            for n, (split, classe) in enumerate(casos):
                nome, resumo = f"ensaio{n}", f"{n:064x}"
                pergunta = "Que doença é esta?"
                imagens.append({"sha256": resumo, "classe": "esca", "splits": {"1": split}})
                manifesto = {"execucao": nome, "parametros": {
                    "tipo": "resposta_imagem", "configuracoes": configuracoes, "itens_previstos": len(modos),
                    "pergunta": pergunta, "imagem_sha256": resumo,
                    "modelos_digest": {modo: configuracoes[modo]["gerador"] for modo in modos},
                    "config_cnn": avaliar.config_cnn().model_dump(mode="json"), "checkpoint_cnn_sha256": "cnn-ensaio",
                    "indice_qdrant": {"colecao": "ensaio", "payloads_sha256": "indice-ensaio"},
                }}
                itens = [item(modo, modo=modo, pergunta=pergunta, imagem_sha256=resumo, referencia=None,
                              partes=[{"texto": "Ensaio."}]) for modo in modos]
                execucoes[nome] = (manifesto, itens)
                linhas = [{"id_afirmacao": f"{modo}:1", "chave_resposta": modo, "pedido_identificacao": "S",
                           "classe_resposta": classe, "afirmacao": "Ensaio.",
                           "imagem_sha256": resumo, "pergunta": pergunta} for modo in modos]
                metricas.csv_gravar(raiz / f"anotacoes/{nome}/consenso.csv", metricas.COLUNAS_ANOTACAO, linhas)
            with patch.object(metricas, "PASTA_ANOTACOES", raiz / "anotacoes"), \
                    patch.object(metricas, "carregar", side_effect=execucoes.__getitem__), \
                    patch.object(metricas, "ler_json", return_value={"imagens": imagens}):
                metricas.resumir(list(execucoes), raiz / "resultados", 10)
            tabelas = raiz / "resultados/tabelas"
            por_execucao = metricas.csv_ler(tabelas / "respostas_imagem.csv")
            conjunto = metricas.csv_ler(tabelas / "acuracia_respostas_imagem.csv")
            exportacao = apoio.ler_json(raiz / "resultados/exportacao.json")
            self.assertEqual([e["nome"] for e in exportacao["execucoes"]], list(execucoes))
            self.assertEqual(exportacao["bootstrap"], 10)
            self.assertEqual(exportacao["execucoes"][0]["itens_sha256"], metricas.assinatura_json(execucoes["ensaio0"][1]))
            consenso = raiz / "anotacoes/ensaio0/consenso.csv"
            self.assertEqual(exportacao["ficheiros_sha256"][consenso.as_posix()], sha256(consenso))
            for folha in metricas.FOLHAS_ANOTACAO[:2]:
                self.assertIsNone(exportacao["ficheiros_sha256"][(consenso.parent / folha).as_posix()])
        self.assertEqual({r["execucao"] for r in por_execucao}, set(execucoes))
        valores = {(r["split"], r["condicao"], r["metrica"]): (r["valor"], r["n_unidades"]) for r in conjunto}
        self.assertEqual({r["split"] for r in conjunto}, {"validacao", "teste"})
        for modo in modos:
            self.assertEqual(valores["validacao", modo, "acuracia_doenca_resposta"], ("0.5", "2"))
            self.assertEqual(valores["validacao", modo, "cobertura_acuracia_doenca_resposta"], (str(2 / 3), "3"))
            self.assertEqual(valores["teste", modo, "acuracia_doenca_resposta"], ("1.0", "1"))

    def test_resumo_conjunto_recusa_pares_incomparaveis(self):
        configuracoes = {modo: carregar_config(modo).model_dump() for modo in ("llm_cnn", "vlm")}
        base = {"configuracoes": configuracoes, "pergunta": "Que doença é esta?", "imagem_sha256": "foto-a"}
        modos = list(configuracoes)
        linhas = [{"execucao": nome, "split": "validacao"} for nome in ("a", "b")]
        casos = (
            ("repetido", {"imagem_sha256": "foto-a"}, modos),
            ("incompleta", {"imagem_sha256": "foto-b"}, modos[:1]),
            ("incompatíveis", {"imagem_sha256": "foto-b", "modelos_digest": {"vlm": "outro"}}, modos),
        )
        for motivo, alteracoes, modos_b in casos:
            execucoes = {
                "a": (base, modos, {("foto-a", base["pergunta"])}),
                "b": ({**base, **alteracoes}, modos_b, {(alteracoes["imagem_sha256"], base["pergunta"])}),
            }
            with self.subTest(motivo=motivo), self.assertRaisesRegex(ErroProjeto, motivo):
                metricas.tabela_acuracia_respostas_imagem(execucoes, linhas)

    def test_folhas_incluem_recusas_e_falhas_sem_inventar_anotacoes(self):
        itens = [item(str(n), estado=estado, imagem_sha256="foto", pergunta="Que doença é esta?", referencia=None,
                      modo="vlm", texto="Texto final.", partes=[]) for n, estado in enumerate(
            ("recusa", "imagem_rejeitada", "erro_formato"),
        )]
        with tempfile.TemporaryDirectory() as tmp, patch.object(metricas, "carregar", return_value=(
            {"parametros": {"tipo": "resposta_imagem"}}, itens,
        )):
            pasta = Path(tmp)
            metricas.preparar_anotacao("ensaio", pasta)
            for nome in ("anotador_1", "anotador_2", "consenso"):
                linhas = metricas.csv_ler(pasta / f"ensaio/{nome}.csv")
                self.assertEqual({r["chave_resposta"] for r in linhas}, {"0", "1", "2"})
                self.assertTrue(all(not r[c] for r in linhas for c in (
                    "pedido_identificacao", "classe_resposta", "resposta_ref", "suportada", "resposta_correta",
                )))
            caminho = pasta / "ensaio/consenso.csv"
            caminho.write_text("anotacao manual a preservar", encoding="utf-8")
            metricas.preparar_anotacao("ensaio", pasta)
            self.assertEqual(caminho.read_text(encoding="utf-8"), "anotacao manual a preservar")


class PercursosAvaliacao(unittest.TestCase):
    def test_avaliacao_guarda_referencia_sem_a_enviar(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(avaliar, "RUNS", Path(tmp)), \
             patch.object(avaliar, "digest_modelo", return_value="digest_ensaio"), \
             patch.object(avaliar, "descrever_colecao", return_value={"pontos": 1}), \
             patch.object(avaliar, "responder", return_value=rag.Resposta(estado="resposta", texto="Ensaio")) as responder:
            args = argparse.Namespace(split="validacao", limite=1, condicoes=["llm_cnn", "llm_cnn_rag"],
                                      execucao="ensaio", repeticoes=1, temperaturas=[0])
            avaliar.avaliar_texto(args)
            chamadas = responder.call_args_list
            self.assertEqual(len(chamadas), 2)
            ref = avaliar.ler_perguntas()[0]
            for chamada in chamadas:
                self.assertEqual(chamada.args[0], ref["pergunta"])
                self.assertNotIn("historico", chamada.kwargs)  # valor predefinido: ()
                self.assertNotIn("imagem", chamada.kwargs)
                self.assertNotIn(ref["resposta_ref"], chamada.args[0])
            itens = list((Path(tmp) / "ensaio/itens").glob("*.json"))
            self.assertEqual(len(itens), 2)
            for ficheiro in itens:
                self.assertEqual(json.loads(ficheiro.read_text(encoding="utf-8"))["referencia"], ref)

    def test_metricas_exportam_por_execucao_sem_alterar_paper(self):
        with patch("sys.argv", ["metricas", "resumir", "--execucoes", "ensaio_a", "ensaio_b"]), \
                patch.object(metricas, "resumir") as resumir:
            metricas.main()
        self.assertEqual(resumir.call_count, 2)
        for chamada, nome in zip(resumir.call_args_list, ("ensaio_a", "ensaio_b")):
            self.assertEqual(chamada.args, ([nome], avaliar.caminho_execucao(nome) / "metricas", 1000))

    def test_exportacao_conjunta_exige_destino_explicito(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch("sys.argv", ["metricas", "resumir", "--execucoes", "ensaio_a", "ensaio_b", "--destino", tmp]), \
                patch.object(metricas, "resumir") as resumir:
            metricas.main()
            resumir.assert_called_once_with(["ensaio_a", "ensaio_b"], Path(tmp), 1000)

    def test_analise_tem_destino_local_a_execucao(self):
        with patch("sys.argv", ["analise", "--execucao", "ensaio"]), patch.object(analise, "analisar") as analisar:
            analise.main()
        analisar.assert_called_once_with("ensaio", avaliar.caminho_execucao("ensaio") / "analise", False)

    def test_verificacoes_nao_substituem_relatorios_anteriores(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(apoio, "RAIZ", Path(tmp)):
            (Path(tmp) / "PROTOCOLO.md").write_text("Protocolo de ensaio", encoding="utf-8")
            primeira = apoio.nova_verificacao("ensaio")
            (primeira / "resultado.txt").write_text("preservar", encoding="utf-8")
            segunda = apoio.nova_verificacao("ensaio")
            self.assertNotEqual(primeira, segunda)
            self.assertEqual(primeira.parent, Path(tmp) / "data/verificacoes")
            self.assertEqual((primeira / "resultado.txt").read_text(encoding="utf-8"), "preservar")
            self.assertEqual(json.loads((segunda / "execucao.json").read_text(encoding="utf-8"))["tipo"], "verificacao_funcional")

    def test_avaliador_recuperacao_calcula_por_id_sem_mapeamento_de_nomes(self):
        pergunta = {"id": "Q1", "pergunta": "Pergunta de ensaio", "doc_id": "D02", "pagina_pdf": "6",
                    "expected_action": "responder", "split": "validacao", "tipo": "sintomas"}
        passagens = [{"doc_id": doc, "nome_documento": "nome_sem_id.pdf", "pagina": pagina, "score": score}
                     for doc, pagina, score in (("D01", 6, 0.9), ("D02", 5, 0.8), ("D02", 6, 0.7))]
        with tempfile.TemporaryDirectory() as tmp:
            saida = Path(tmp) / "recuperacao.csv"
            with patch("sys.argv", ["recuperacao", "--reranker", "--saida", str(saida)]), \
                    patch.object(avaliar_recuperacao, "resolver_caminho", return_value=Path("ensaio.csv")), \
                    patch.object(avaliar_recuperacao, "carregar_perguntas", return_value=[pergunta]), \
                    patch.object(avaliar_recuperacao, "obter_cliente", return_value=object()), \
                    patch.object(avaliar_recuperacao, "descrever_colecao", return_value={"documentos": ["D01", "D02"]}), \
                    patch.object(avaliar_recuperacao, "pesquisar_query_qdrant", return_value=passagens):
                avaliar_recuperacao.main()
            linha = metricas.csv_ler(saida)[0]
            self.assertEqual(linha["rank_documento"], "2")
            self.assertEqual(linha["rank_pág ±0"], "3")
            self.assertEqual(linha["rank_pág ±1"], "2")

    def test_comparacao_visual_inclui_imagens_outro_para_medir_rejeicao(self):
        manifesto = apoio.ler_json(FICHEIRO_SPLITS)
        validar_manifesto(manifesto, [1])
        # Com Outro primeiro e limite 1, a imagem avaliada tem de ser a de Outro.
        manifesto["imagens"].sort(key=lambda i: i["classe"] != "outro")
        folha = next(i for i in manifesto["imagens"] if i["splits"]["1"] == "validacao")
        self.assertEqual(folha["classe"], "outro")
        with tempfile.TemporaryDirectory() as tmp:
            raiz = Path(tmp)
            foto = raiz / folha["id"]
            foto.parent.mkdir(parents=True)
            Image.new("RGB", (8, 8), "green").save(foto)
            folha["sha256"] = sha256(foto)
            apoio.gravar_json(raiz / "splits.json", manifesto)
            args = argparse.Namespace(splits=raiz / "splits.json", seeds=[1], split="validacao",
                                      limite=1, modelos=["vlm"], imagens=raiz, execucao="folhas")
            visual = Visual(motor="VLM", estado="rejeitada")
            with patch.object(avaliar, "RUNS", raiz), patch.object(avaliar, "digest_modelo", return_value="ensaio"), \
                    patch.object(avaliar, "analisar_vlm", return_value=visual) as classificar:
                avaliar.avaliar_imagem(args)
            classificar.assert_called_once()
            item_guardado = apoio.ler_json(next((raiz / "folhas/itens").glob("*.json")))
            self.assertEqual(item_guardado["imagem"], folha["id"])
            self.assertEqual(item_guardado["classe_ref"], "outro")
            self.assertTrue(metricas.acertou(item_guardado))

    def test_stream_vazio_do_ollama_e_erro_de_formato(self):
        from unittest.mock import MagicMock
        from src import modelos
        cliente = MagicMock()
        cliente.bind.return_value.invoke.side_effect = ValueError("No data received from Ollama stream.")
        with patch.object(modelos, "cliente_chat", return_value=cliente):
            with self.assertRaises(modelos.ErroFormato):
                modelos.conversar(carregar_config("vlm"), [], Visual)
        cliente.bind.return_value.invoke.side_effect = ValueError("outro erro")
        with patch.object(modelos, "cliente_chat", return_value=cliente):
            with self.assertRaises(ValueError):
                modelos.conversar(carregar_config("vlm"), [], Visual)

    def test_manifesto_regista_o_hash_do_checkpoint_e_nao_de_uma_imagem(self):
        manifesto = apoio.ler_json(FICHEIRO_SPLITS)
        registado = manifesto["proveniencia"]["checkpoint_sha256"]
        self.assertEqual(registado, preparar_cnn.CHECKPOINT_SHA256)
        self.assertNotIn(registado, {i["sha256"] for i in manifesto["imagens"]})

    def test_metricas_principais_so_nas_folhas_e_rejeicao_no_outro(self):
        def visual(ref, estado, classe=None, modo="vlm"):
            return {"modo": modo, "seed": 1, "split": "validacao", "modelo": "ensaio", "latencia_s": 1,
                    "imagem": f"{ref}_{estado}_{classe}.jpg", "classe_ref": ref, "estado": estado,
                    "visual": {"classe": classe, "confianca": 0.9 if classe else None}}
        itens = [
            visual("esca", "ok", "esca"), visual("esca", "ok", "black_rot"),
            visual("black_rot", "ok", "black_rot"), visual("saudavel", "rejeitada"),
            visual("leaf_blight", "incerta", "leaf_blight"),
            # Uma imagem Outro classificada como esca não pode mexer nas métricas das folhas.
            visual("outro", "rejeitada"), visual("outro", "ok", "esca"),
        ]
        valores = metricas.valores_imagem(itens)
        self.assertAlmostEqual(valores["acuracia"], 2 / 5)
        self.assertAlmostEqual(valores["recall_esca"], 1 / 2)
        self.assertEqual(valores["precisao_esca"], 1)
        self.assertAlmostEqual(valores["precisao_black_rot"], 1 / 2)
        self.assertIsNone(valores["precisao_saudavel"])
        self.assertAlmostEqual(valores["f1_black_rot"], 2 / 3)
        self.assertAlmostEqual(valores["macro_f1"], (2 / 3 + 2 / 3 + 0 + 0) / 4)
        self.assertAlmostEqual(valores["cobertura"], 3 / 5)
        self.assertAlmostEqual(valores["falsa_rejeicao_folhas"], 1 / 5)
        self.assertAlmostEqual(valores["rejeicao_outro"], 1 / 2)
        self.assertNotIn("log_loss", valores)
        self.assertEqual(sum(b["n"] for b in metricas.calibracao_imagem(itens)), 3)
        tabela = metricas.tabela_imagem({"execucao": "ensaio"}, itens, bootstrap=5)
        sem_probabilidades = {l["metrica"]: l["valor"] for l in tabela if l["metrica"] in ("log_loss", "roc_auc_ovr_macro")}
        self.assertEqual(sem_probabilidades, {"log_loss": "não aplicável", "roc_auc_ovr_macro": "não aplicável"})
        confusao = {(l["classe_real"], l["saida"]): l["n"] for l in metricas.confusao_imagem({"execucao": "ensaio"}, itens)}
        self.assertEqual(confusao["outro", "rejeitada"], 1)
        self.assertEqual(confusao["leaf_blight", "incerta"], 1)
        self.assertEqual(confusao["esca", "black_rot"], 1)

    def test_log_loss_e_roc_auc_da_cnn_calculados_a_mao(self):
        def cnn(ref, **probabilidades):
            completas = {c: 0.0 for c in ("saudavel", "esca", "leaf_blight", "black_rot", "outro")}
            return {"classe_ref": ref, "visual": {"probabilidades": {**completas, **probabilidades}}}
        itens = [cnn("esca", esca=0.8, outro=0.2), cnn("esca", esca=0.4, black_rot=0.6),
                 cnn("black_rot", esca=0.5, black_rot=0.5), cnn("outro", outro=1.0)]
        valores = metricas.valores_probabilisticos(itens)
        import math
        self.assertAlmostEqual(valores["log_loss"], -(math.log(0.8) + math.log(0.4) + math.log(0.5) + math.log(1.0)) / 4)
        # esca: positivos 0.8 e 0.4 contra 0.5 e 0 -> 3 de 4 pares; black_rot: 0.5 contra 0, 0.6, 0 -> 2/3;
        # outro: 1.0 contra 0.2, 0, 0 -> 1. Saudável e leaf_blight não têm positivos e ficam de fora.
        self.assertAlmostEqual(valores["roc_auc_ovr_macro"], (3 / 4 + 2 / 3 + 1) / 3)
        self.assertEqual(metricas.valores_probabilisticos([{"classe_ref": "esca", "visual": {"classe": "esca"}}]), {})

    def test_cli_textual_inclui_tres_condicoes(self):
        with patch("sys.argv", ["avaliar", "texto", "--execucao", "ensaio"]), \
                patch.object(avaliar, "avaliar_texto") as executar:
            avaliar.main()
        self.assertEqual(executar.call_args.args[0].condicoes, list(avaliar.CONDICOES_TEXTO))

    def test_cnn_nao_recebe_imagem_nem_sinais_inventados_no_prompt(self):
        visual = Visual(motor="CNN", estado="ok", classe="esca", confianca=0.8)
        mensagens = rag.mensagens_resposta(carregar_config("llm_cnn"), "Que sinais vês?", [],
                                          visual, Image.new("RGB", (8, 8)), {})
        self.assertIn("Não recebes a fotografia", mensagens[-1].content)
        self.assertIn('"sinais_observados": null', mensagens[-1].content)
        self.assertIsInstance(mensagens[-1].content, str)

    def test_ato_numerado_ausente_segue_a_pesquisa_e_o_limiar(self):
        # Sem regra documental: a recusa vem do limiar do reranker, como nas outras perguntas.
        pergunta = "Segundo o Edital 2/2025, que medidas se aplicam à vinha?"
        with patch.object(rag, "recuperar", return_value=[]) as pesquisar:
            r = rag.responder(pergunta, "llm_cnn_rag", registar=True)
        self.assertEqual((r.estado, r.motivo), ("recusa", "similaridade"))
        self.assertEqual(pesquisar.call_args.args[1], pergunta)

    def test_quatro_modos_mesma_foto_sem_historico_e_folhas_de_anotacao(self):
        with tempfile.TemporaryDirectory() as tmp:
            raiz = Path(tmp)
            foto, checkpoint = raiz / "folha.png", raiz / "cnn.keras"
            Image.new("RGB", (8, 8), "green").save(foto)
            checkpoint.write_bytes(b"checkpoint de ensaio, sem pesos")
            cfg_cnn = avaliar.config_cnn().model_copy(update={"checkpoint": str(checkpoint)})
            modos = ["llm_cnn", "llm_cnn_rag", "vlm", "vlm_rag"]
            args = argparse.Namespace(foto=foto, pergunta="Que sinais devo confirmar?", execucao="foto", condicoes=modos)
            resposta = rag.Resposta(estado="resposta", texto="É uma hipótese.", partes=[
                {"texto": "É uma hipótese.", "fontes": [], "trechos": []},
            ])

            def resposta_ensaio(pergunta, modo, **kwargs):
                chamadas = []
                multimodal = {"papel": "human", "conteudo": [pergunta, "[fotografia]"]}
                if modo.startswith("vlm"):
                    chamadas.append({"etapa": "analise_visual", "mensagens": [multimodal]})
                if modo == "vlm_rag":
                    chamadas.append({"etapa": "revisao", "mensagens": [multimodal]})
                else:
                    chamadas.append({"etapa": "geracao", "mensagens": [
                        {"papel": "human", "conteudo": f"{pergunta} [fotografia]"},
                    ]})
                return resposta.model_copy(update={"chamadas": chamadas})

            with patch.object(avaliar, "RUNS", raiz), patch.object(avaliar, "config_cnn", return_value=cfg_cnn), \
                    patch.object(preparar_cnn, "CHECKPOINT_SHA256", sha256(checkpoint)), \
                    patch.object(avaliar, "digest_modelo", return_value="digest de ensaio"), \
                    patch.object(avaliar, "descrever_colecao", return_value={"pontos": 1}), \
                    patch.object(avaliar, "responder", side_effect=resposta_ensaio) as responder:
                avaliar.avaliar_respostas_imagem(args)
            chamadas = responder.call_args_list
            self.assertEqual([c.args[1] for c in chamadas], modos)
            for c in chamadas:
                self.assertEqual(c.args[0], args.pergunta)
                self.assertEqual(set(c.kwargs), {"historico", "imagem", "config", "registar"})
                self.assertEqual(c.kwargs["historico"], ())
                self.assertIs(c.kwargs["imagem"], chamadas[0].kwargs["imagem"])
            ficheiros = list((raiz / "foto/itens").glob("*.json"))
            self.assertEqual(len(ficheiros), 4)
            itens = [json.loads(f.read_text()) for f in ficheiros]
            self.assertEqual({i["imagem_sha256"] for i in itens}, {sha256(foto)})
            self.assertEqual({i["modo"]: i["imagem_na_geracao_final"] for i in itens}, {
                "llm_cnn": False, "llm_cnn_rag": False, "vlm": False, "vlm_rag": True,
            })
            manifesto = json.loads((raiz / "foto/execucao.json").read_text())
            with patch.object(metricas, "carregar", return_value=(manifesto, itens)):
                metricas.preparar_anotacao("foto", raiz / "anotacoes")
            linhas = metricas.csv_ler(raiz / "anotacoes/foto/anotador_1.csv")
            self.assertEqual(len(linhas), 4)
            self.assertEqual({r["imagem_sha256"] for r in linhas}, {sha256(foto)})
            tabela = metricas.tabela_respostas_imagem(manifesto, itens, raiz / "anotacoes")
            self.assertEqual({r["condicao"] for r in tabela}, set(modos))
            self.assertNotIn("acuracia", {r["metrica"] for r in tabela})
            self.assertNotIn("fidelidade", {r["metrica"] for r in tabela})
            # Uma anotação real desbloqueia a métrica; uma folha vazia nunca produz zero fictício.
            linhas[0]["suportada"] = "N"
            linhas[0]["resposta_correta"] = "S"
            metricas.csv_gravar(raiz / "anotacoes/foto/consenso.csv", metricas.COLUNAS_ANOTACAO, linhas)
            tabela = metricas.tabela_respostas_imagem(manifesto, itens, raiz / "anotacoes")
            self.assertEqual([r["valor"] for r in tabela if r["metrica"] == "fidelidade"], [0])
            self.assertEqual([r["valor"] for r in tabela if r["metrica"] == "correcao_humana"], [1])

    def test_vlm_sem_rag_nao_exige_checkpoint_ou_qdrant(self):
        with tempfile.TemporaryDirectory() as tmp:
            foto = Path(tmp) / "folha.png"
            Image.new("RGB", (8, 8)).save(foto)
            args = argparse.Namespace(foto=foto, pergunta="Folha?", execucao="vlm", condicoes=["vlm"])
            with patch.object(avaliar, "RUNS", Path(tmp)), \
                    patch.object(avaliar, "config_cnn", side_effect=AssertionError("CNN chamada")), \
                    patch.object(avaliar, "descrever_colecao", side_effect=AssertionError("Qdrant chamado")), \
                    patch.object(avaliar, "digest_modelo", return_value="ensaio"), \
                    patch.object(avaliar, "responder", return_value=rag.Resposta(estado="recusa", texto="Ensaio")):
                avaliar.avaliar_respostas_imagem(args)
            item_guardado = apoio.ler_json(Path(tmp) / "vlm/itens/vlm.json")
            self.assertIs(item_guardado["imagem_na_geracao_final"], False)

    def test_erro_formato_deixa_indeterminado_se_foto_chegou_a_geracao(self):
        with tempfile.TemporaryDirectory() as tmp:
            raiz = Path(tmp)
            foto = raiz / "folha.png"
            Image.new("RGB", (8, 8), "green").save(foto)
            args = argparse.Namespace(foto=foto, pergunta="Folha?", execucao="vlm", condicoes=["vlm"])
            with patch.object(avaliar, "RUNS", raiz), \
                    patch.object(avaliar, "digest_modelo", return_value="ensaio"), \
                    patch.object(avaliar, "responder", side_effect=avaliar.ErroFormato("Resposta inválida")):
                avaliar.avaliar_respostas_imagem(args)
            item_guardado = apoio.ler_json(raiz / "vlm/itens/vlm.json")
            self.assertEqual(item_guardado["estado"], "erro_formato")
            self.assertIsNone(item_guardado["imagem_na_geracao_final"])


if __name__ == "__main__":
    unittest.main()
