"""Execução, retoma e bootstrap de conversas com respostas simuladas."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from estudo import avaliar, avaliar_conversas, metricas
from src.apoio import ErroProjeto, gravar_json, sha256
from src.rag import Resposta


class ConversasImagem(unittest.TestCase):
    def test_lote_retoma_o_turno_anterior_e_reamostra_fotografias(self):
        casos = [
            {"id_caso": "P01", "foto": "a.jpg", "pergunta_1": "Que doença?",
             "pergunta_2": "Como resolver?", "conjunto": "piloto"},
            {"id_caso": "P02", "foto": "b.jpg", "pergunta_1": "Que doença?",
             "pergunta_2": "Como resolver?", "conjunto": "piloto"},
        ]
        chamadas = []
        falhar_seguimento = True

        def responder(pergunta, modo, historico=(), imagem=None, *, config, registar, nova_foto=True):
            nonlocal falhar_seguimento
            chamadas.append((modo, config.seed, pergunta))
            self.assertTrue(registar)
            marcador = f"{modo} {config.seed}"
            if pergunta == "Como resolver?":
                self.assertIsNone(imagem)
                self.assertFalse(nova_foto)
                self.assertEqual(len(historico), 1)
                self.assertEqual(historico[0]["modo"], modo)
                self.assertEqual(historico[0]["pergunta"], "Que doença?")
                self.assertEqual(historico[0]["resposta"]["texto"], marcador)
                if falhar_seguimento:
                    falhar_seguimento = False
                    raise ErroProjeto("Interrupção simulada")
            else:
                self.assertEqual(historico, ())
                self.assertIsInstance(imagem, Image.Image)
            return Resposta(estado="resposta", texto=marcador,
                            partes=[{"texto": marcador, "fontes": [], "trechos": []}],
                            fontes=[{"doc": "D02", "pagina": 1}])

        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            anotacoes = pasta / "anotacoes"
            csv_casos = pasta / "casos.csv"
            splits = pasta / "splits.json"
            metricas.csv_gravar(csv_casos, avaliar_conversas.COLUNAS, casos)
            imagens = []
            for caso, cor, classe in zip(casos, ("red", "green"), ("esca", "black_rot"), strict=True):
                foto = pasta / caso["foto"]
                Image.new("RGB", (4, 4), cor).save(foto)
                imagens.append({"id": caso["foto"], "sha256": sha256(foto),
                                "classe": classe, "splits": {"1": "validacao"}})
            gravar_json(splits, {"imagens": imagens})
            args = SimpleNamespace(casos=csv_casos, conjunto="piloto", caso=(), temperatura=0,
                                   execucao="ensaio", repeticoes=3)
            with (
                patch.object(avaliar_conversas, "PASTA_IMAGENS", pasta),
                patch.object(avaliar_conversas, "FICHEIRO_SPLITS", splits),
                patch.object(metricas, "FICHEIRO_SPLITS", splits),
                patch.object(avaliar, "RUNS", pasta / "execucoes"),
                patch.object(metricas, "PASTA_ANOTACOES", anotacoes),
                patch.object(avaliar_conversas, "validar_checkpoint", return_value="cnn"),
                patch.object(avaliar_conversas, "descrever_colecao", return_value={"colecao": "ensaio"}),
                patch.object(avaliar_conversas, "digest_modelo", return_value="modelo"),
                patch.object(avaliar_conversas, "responder", side_effect=responder),
                patch.object(avaliar_conversas, "preparar_anotacao", side_effect=lambda n: (
                    metricas.preparar_anotacao(n, destino=anotacoes)
                )),
            ):
                with self.assertRaisesRegex(ErroProjeto, "Interrupção simulada"):
                    avaliar_conversas.avaliar(args)
                with self.assertRaisesRegex(ErroProjeto, "retomar"):
                    metricas.carregar(args.execucao)
                avaliar_conversas.avaliar(args)
                self.assertEqual(len(chamadas), 25)
                avaliar_conversas.avaliar(args)
                self.assertEqual(len(chamadas), 25)
                manifesto, itens = metricas.carregar(args.execucao)
                self.assertEqual(len(itens), 24)
                self.assertEqual(manifesto["parametros"]["itens_previstos"], 24)
                for item in itens:
                    if item["turno"] == 2:
                        self.assertEqual(item["turno_anterior"], item["chave"].replace("_t2", "_t1"))

                folhas = anotacoes / args.execucao
                consenso = folhas / "consenso.csv"
                linhas = metricas.csv_ler(consenso)
                self.assertEqual(len(linhas), 24)
                for linha in linhas:
                    caso, turno = linha["id_pergunta"].split("-")
                    identificacao = turno == "T1"
                    self.assertEqual(linha["pedido_identificacao"], "S" if identificacao else "N")
                    e_vlm = linha["condicao"] == "vlm_rag"
                    if identificacao:
                        linha["classe_resposta"] = "black_rot" if caso == "P02" and e_vlm else "esca"
                    else:
                        linha["resposta_correta"] = "N" if caso == "P02" and e_vlm else "S"
                    linha["suportada"] = "S"
                metricas.csv_gravar(consenso, metricas.COLUNAS_ANOTACAO, linhas)
                destino = pasta / "metricas"
                metricas.resumir([args.execucao], destino, 1000)
                tabela = metricas.csv_ler(destino / "tabelas/conversas_imagem.csv")
                por_medida = {(r["condicao"], r["turno"], r["metrica"]): r for r in tabela}
                diferenca = "vlm_rag - llm_cnn_rag"
                doenca = por_medida[diferenca, "1", "diferenca_acuracia_doenca_resposta"]
                self.assertEqual((doenca["valor"], doenca["ic95_inf"], doenca["ic95_sup"], doenca["n_unidades"]),
                                 ("0.5", "0.0", "1.0", "2"))
                seguimento = por_medida[diferenca, "2", "diferenca_correcao_seguimento"]
                self.assertEqual((seguimento["valor"], seguimento["ic95_inf"], seguimento["ic95_sup"]),
                                 ("-0.5", "-1.0", "0.0"))
                self.assertEqual(por_medida["llm_cnn_rag", "1", "consistencia_classe"]["valor"], "1.0")

    def test_fotografia_em_falta_e_split_divergente_bloqueiam_o_lote(self):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            casos = pasta / "casos.csv"
            linha = dict(id_caso="C01", foto="a.jpg", pergunta_1="Que doença?",
                         pergunta_2="Como resolver?", conjunto="holdout")
            metricas.csv_gravar(casos, avaliar_conversas.COLUNAS, [linha])
            with patch.object(avaliar_conversas, "PASTA_IMAGENS", pasta), \
                    patch.object(avaliar_conversas, "referencias_respostas_imagem", return_value=({}, {})):
                with self.assertRaisesRegex(ErroProjeto, "Fotografias em falta"):
                    avaliar_conversas.ler_casos(casos, "holdout")
                Image.new("RGB", (4, 4)).save(pasta / "a.jpg")
                with self.assertRaisesRegex(ErroProjeto, "não pertence"):
                    avaliar_conversas.ler_casos(casos, "holdout")
