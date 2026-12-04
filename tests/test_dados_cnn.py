"""Verificação do modelo recebido e das partições usadas no estudo."""
import argparse
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from estudo import FICHEIRO_SPLITS, avaliar, preparar_cnn, verificar_cnn
from estudo.preparar_cnn import divisoes_originais, validar_manifesto
from src import rag
from src.apoio import ErroProjeto, gravar_json, ler_json, sha256
from src.imagem import config_cnn


class VerificadorCNN(unittest.TestCase):
    def test_verificador_confere_saida_e_rejeicao_sem_codigo_de_origem(self):
        for aceite, valores in ((True, [0.05, 0.05, 0.05, 0.8, 0.05]),
                               (False, [0.05, 0.05, 0.05, 0.05, 0.8])):
            probabilidades = dict(zip(config_cnn().classes, valores))
            visual = rag.Visual(motor="CNN", estado="ok" if aceite else "rejeitada",
                                classe="leaf_blight" if aceite else None, confianca=0.8,
                                probabilidades=probabilidades)
            with self.subTest(aceite=aceite), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(verificar_cnn, "carregar_modelo") as carregar, \
                    patch.object(verificar_cnn, "imagens_validacao", return_value={"outro": {"id": "ensaio.png"}}), \
                    patch.object(verificar_cnn, "ler_imagem", return_value=Image.new("RGB", (8, 8))), \
                    patch.object(verificar_cnn, "preparar_imagem", return_value=np.zeros((1, 224, 224, 3), dtype=np.float32)), \
                    patch.object(verificar_cnn, "analisar_cnn", return_value=visual), \
                    patch.object(verificar_cnn, "version", return_value="simulada"), \
                    patch.object(verificar_cnn, "validar_checkpoint", return_value="ensaio"):
                modelo = carregar.return_value
                modelo.input_shape, modelo.output_shape = (None, 224, 224, 3), (None, 5)
                modelo.predict.return_value = np.array([valores])
                modelo.count_params.return_value = 23597957
                camada = modelo.layers[-1]
                camada.name = "saida"
                camada.get_config.return_value = {"activation": "softmax"}
                modelo.layers = [camada]
                verificar_cnn.verificar_modelo(Path(tmp))
                relatorio = ler_json(Path(tmp) / "modelo_real.json")
                self.assertTrue(relatorio["inferencia_em_imagens"])
                self.assertTrue(relatorio["casos_validacao"][0]["rejeicao_consistente"])
                self.assertNotIn("paridade", json.dumps(relatorio))

    def test_checkpoint_trocado_e_rejeitado_mesmo_com_hash_no_manifesto(self):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            checkpoint = pasta / "resnet50_seed1.keras"
            checkpoint.write_bytes(b"checkpoint trocado")
            foto = pasta / "folha.png"
            Image.new("RGB", (8, 8)).save(foto)
            splits = pasta / "splits.json"
            manifesto = ler_json(FICHEIRO_SPLITS)
            manifesto["proveniencia"]["checkpoint_sha256"] = sha256(checkpoint)
            gravar_json(splits, manifesto)
            cfg = config_cnn().model_copy(update={"checkpoint": str(checkpoint)})
            classificacao = argparse.Namespace(splits=splits, seeds=[1], split="validacao", limite=1,
                                                modelos=["cnn"], cnn_checkpoint=str(checkpoint),
                                                execucao="ensaio-imagem", imagens=pasta)
            respostas = argparse.Namespace(foto=foto, pergunta="Que doença é esta?",
                                            condicoes=["llm_cnn"], execucao="ensaio-respostas")
            with patch.object(preparar_cnn, "config_cnn", return_value=cfg), \
                    patch.object(avaliar, "config_cnn", return_value=cfg), \
                    patch.object(verificar_cnn, "config_cnn", return_value=cfg), \
                    patch.object(avaliar, "RUNS", pasta):
                for comando, argumentos in ((preparar_cnn.preparar, (pasta,)),
                                             (avaliar.avaliar_imagem, (classificacao,)),
                                             (avaliar.avaliar_respostas_imagem, (respostas,)),
                                             (verificar_cnn.verificar_modelo, (pasta, True))):
                    with self.subTest(comando=comando.__name__), self.assertRaisesRegex(ErroProjeto, "SHA-256 da entrega"):
                        comando(*argumentos)


class DivisoesCNN(unittest.TestCase):
    def setUp(self):
        self.manifesto = ler_json(FICHEIRO_SPLITS)

    def test_divisoes_coincidem_com_treino_e_holdout_fica_separado(self):
        validar_manifesto(self.manifesto, [1])
        self.assertEqual({k: len(v) for k, v in divisoes_originais(1).items()},
                         {"treino": 454, "validacao": 98, "teste": 99, "holdout": 64})
        self.assertEqual(self.manifesto["seeds"], [1])

    def test_seed_sem_checkpoint_e_recusada(self):
        with self.assertRaisesRegex(ErroProjeto, "seed de treino 1"):
            validar_manifesto(self.manifesto, [0])

    def test_trocar_treino_por_teste_ou_repetir_imagem_falha(self):
        adulterado = copy.deepcopy(self.manifesto)
        item = next(i for i in adulterado["imagens"] if i["splits"]["1"] == "treino")
        item["splits"]["1"] = "teste"
        with self.assertRaisesRegex(ErroProjeto, "não corresponde"):
            validar_manifesto(adulterado, [1])
        adulterado = copy.deepcopy(self.manifesto)
        adulterado["imagens"].append(adulterado["imagens"][0])
        with self.assertRaisesRegex(ErroProjeto, "duplicados"):
            validar_manifesto(adulterado, [1])
