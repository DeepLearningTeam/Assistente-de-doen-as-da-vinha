"""Verificação do modelo recebido e das partições usadas no estudo."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from estudo import FICHEIRO_SPLITS, verificar_cnn
from estudo.preparar_cnn import divisoes_originais, validar_manifesto
from src import rag
from src.apoio import ErroProjeto, ler_json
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
                    patch.object(verificar_cnn, "sha256", return_value="ensaio"):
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
