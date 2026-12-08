"""Âmbito da versão alinhada: muda o texto da recusa, o histórico e as junções da consulta, nunca a decisão."""
import unittest
from unittest.mock import patch

from PIL import Image

from src.config import carregar_config
from src.imagem import Visual
from src.modelos import ErroFormato
from src.rag import RECUSA, TEXTOS_RECUSA, Ambito, Parte, Resposta, decidir_ambito, responder

PASSAGEM = {
    "id": "D01:1:1", "doc": "D01", "pagina": 1, "data": "2020", "contexto": "Portugal",
    "titulo": "Documento de ensaio", "entidade": "Ensaio", "url": "https://example.org/ensaio.pdf",
    "texto": "Este documento apresenta exemplos de doenças.", "similaridade": 0.95,
}
FRACA = {**PASSAGEM, "similaridade": 0.2}
GERADA = ([Parte("Exemplo de resposta.", [1])], "")


def ambito(**campos):
    base = {"tipo": "pergunta", "continua_anterior": False, "sobre_a_fotografia": False,
            "varias_perguntas": False, "correcao": ""}
    return Ambito(**{**base, **campos})


def turno_texto(pergunta, texto="Resposta anterior com factos."):
    return {"pergunta": pergunta, "modo": "llm_cnn_rag", "com_foto": False, "nova_foto": False,
            "resposta": Resposta(estado="resposta", texto=texto).model_dump()}


def turno_visual(classe="black_rot"):
    visual = Visual(motor="CNN", estado="ok", classe=classe, confianca=0.9, descricao="")
    return {"pergunta": "Que doença tem esta folha?", "modo": "llm_cnn_rag", "com_foto": True, "nova_foto": True,
            "resposta": Resposta(estado="resposta", texto="Hipótese de black rot.", visual=visual).model_dump()}


class AmbitoTest(unittest.TestCase):
    def correr(self, pergunta, historico=(), decisao=None, passagens=(PASSAGEM,), imagem=None, modo="llm_cnn_rag"):
        with patch("src.rag.decidir_ambito", return_value=decisao), \
                patch("src.rag.recuperar", return_value=list(passagens)) as pesquisa, \
                patch("src.rag.gerar_partes", return_value=GERADA) as gerar, \
                patch("src.rag.analisar_cnn", return_value=Visual(
                    motor="CNN", estado="ok", classe="esca", confianca=0.9, descricao="")):
            resposta = responder(pergunta, modo, list(historico), imagem)
        consulta = pesquisa.call_args.args[1] if pesquisa.called else None
        mensagens = gerar.call_args.args[1] if gerar.called else None
        return resposta, consulta, mensagens

    def test_ambito_nao_impede_resposta_com_fonte_acima_do_corte(self):
        for tipo in ("saudacao", "fora"):
            with self.subTest(tipo=tipo):
                resposta, consulta, _ = self.correr("Quando se poda a vinha?", decisao=ambito(tipo=tipo))
                self.assertEqual(resposta.estado, "resposta")
                self.assertEqual(consulta, "Quando se poda a vinha?")

    def test_ambito_so_escolhe_o_texto_da_recusa(self):
        casos = [
            (ambito(tipo="saudacao"), TEXTOS_RECUSA["saudacao"]),
            (ambito(tipo="fora"), TEXTOS_RECUSA["fora"]),
            (ambito(varias_perguntas=True), TEXTOS_RECUSA["varias_perguntas"]),
            (ambito(sobre_a_fotografia=True), TEXTOS_RECUSA["sem_fotografia"]),
            (ambito(), RECUSA),
            (None, RECUSA),
        ]
        for decisao, texto in casos:
            with self.subTest(decisao=decisao):
                resposta, _, _ = self.correr("olá", decisao=decisao, passagens=[FRACA])
                self.assertEqual((resposta.estado, resposta.motivo), ("recusa", "similaridade"))
                self.assertEqual(resposta.texto, texto)

    def test_sem_historico_a_consulta_e_sempre_a_pergunta_escrita(self):
        # É o percurso das perguntas de avaliação: texto, sem fotografia e com histórico vazio.
        for decisao in (ambito(continua_anterior=True), ambito(sobre_a_fotografia=True), None):
            with self.subTest(decisao=decisao):
                _, consulta, mensagens = self.correr("Como se trata?", decisao=decisao)
                self.assertEqual(consulta, "Como se trata?")
                self.assertNotIn("Perguntas anteriores", str(mensagens[-1].content))

    def test_seguimento_junta_a_pergunta_anterior_e_envia_so_perguntas(self):
        historico = [turno_texto("O que é a esca?", texto="Factos antigos da resposta.")]
        _, consulta, mensagens = self.correr("E como se trata?", historico, ambito(continua_anterior=True))
        self.assertEqual(consulta, "O que é a esca? E como se trata?")
        pedido = str(mensagens[-1].content)
        self.assertIn("O que é a esca?", pedido)
        self.assertNotIn("Factos antigos da resposta.", pedido)
        self.assertEqual(len(mensagens), 2)

    def test_pergunta_autonoma_nao_recebe_historico(self):
        historico = [turno_texto("O que é o míldio?")]
        _, consulta, mensagens = self.correr("O que é a esca?", historico, ambito())
        self.assertEqual(consulta, "O que é a esca?")
        self.assertNotIn("O que é o míldio?", str(mensagens[-1].content))

    def test_caso_visual_junta_a_hipotese_so_quando_a_mensagem_e_sobre_a_folha(self):
        hipotese = "Podridão-negra (black rot)"
        casos = [
            (ambito(sobre_a_fotografia=True), f"Isto espalha-se? {hipotese}"),
            (ambito(continua_anterior=True), f"Isto espalha-se? {hipotese}"),
            (None, f"Isto espalha-se? {hipotese}"),
            (ambito(), "Isto espalha-se?"),
        ]
        for decisao, esperada in casos:
            with self.subTest(decisao=decisao):
                _, consulta, _ = self.correr("Isto espalha-se?", [turno_visual()], decisao)
                self.assertEqual(consulta, esperada)

    def test_fotografia_no_turno_junta_sempre_a_hipotese(self):
        imagem = Image.new("RGB", (20, 20))
        _, consulta, _ = self.correr("Quando se poda a vinha?", decisao=ambito(), imagem=imagem)
        self.assertEqual(consulta, "Quando se poda a vinha? Esca (doença do lenho da videira)")

    def test_correcao_num_caso_visual_fica_registada_e_segue_para_a_pesquisa(self):
        resposta, consulta, _ = self.correr("Não é black rot, é míldio.", [turno_visual()],
                                            ambito(correcao="míldio"))
        self.assertEqual((resposta.estado, resposta.correcao), ("correcao", "míldio"))
        self.assertIsNone(consulta)
        historico = [turno_visual(), {"pergunta": "Não é black rot, é míldio.", "modo": "llm_cnn_rag",
                                      "resposta": resposta.model_dump()}]
        _, consulta, mensagens = self.correr("Como se trata?", historico, ambito(sobre_a_fotografia=True))
        self.assertEqual(consulta, "Como se trata? míldio")
        self.assertIn("Doença indicada pelo utilizador", str(mensagens[-1].content))

    def test_correcao_inventada_ou_sem_caso_visual_e_ignorada(self):
        casos = [
            ([turno_visual()], ambito(correcao="oídio")),  # o nome não consta da mensagem
            ([], ambito(correcao="míldio")),  # não há caso visual
        ]
        for historico, decisao in casos:
            with self.subTest(decisao=decisao, historico=bool(historico)):
                resposta, consulta, _ = self.correr("Não é black rot, é míldio.", historico, decisao)
                self.assertNotEqual(resposta.estado, "correcao")
                self.assertIsNotNone(consulta)

    def test_sem_historico_o_ambito_so_e_pedido_quando_ha_recusa(self):
        for passagens, chamadas in (([PASSAGEM], 0), ([FRACA], 1)):
            with self.subTest(chamadas=chamadas), \
                    patch("src.rag.decidir_ambito", return_value=None) as decidir, \
                    patch("src.rag.recuperar", return_value=passagens), \
                    patch("src.rag.gerar_partes", return_value=GERADA):
                responder("Quando se poda a vinha?", "llm_cnn_rag")
            self.assertEqual(decidir.call_count, chamadas)

    def test_com_historico_o_ambito_e_pedido_antes_da_pesquisa(self):
        with patch("src.rag.decidir_ambito", return_value=ambito()) as decidir, \
                patch("src.rag.recuperar", return_value=[PASSAGEM]), \
                patch("src.rag.gerar_partes", return_value=GERADA):
            responder("E como se trata?", "llm_cnn_rag", [turno_texto("O que é a esca?")])
        decidir.assert_called_once()

    def test_pergunta_repetida_nao_se_junta_a_si_propria(self):
        historico = [turno_texto("O que é a esca?")]
        _, consulta, _ = self.correr("o que é a esca?", historico, ambito(continua_anterior=True))
        self.assertEqual(consulta, "o que é a esca?")

    def test_ambito_usa_o_modelo_de_texto_em_todos_os_modos(self):
        for modo in ("llm_cnn_rag", "vlm_rag"):
            config = carregar_config(modo)
            with self.subTest(modo=modo), patch("src.rag.conversar", return_value=ambito()) as modelo:
                decidir_ambito(config, "olá", None, False, None)
            self.assertEqual(modelo.call_args.args[0].modelo, config.llm_modelo)

    def test_falha_do_modelo_no_ambito_devolve_none(self):
        config = carregar_config("llm_cnn_rag")
        with patch("src.rag.conversar", side_effect=ErroFormato("saída inválida", etapa="ambito")):
            self.assertIsNone(decidir_ambito(config, "olá", None, False, None))


if __name__ == "__main__":
    unittest.main()
