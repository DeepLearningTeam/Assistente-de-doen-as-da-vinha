"""Regressões do contexto de fotografia e da pergunta de seguimento."""
import unittest
from unittest.mock import patch

# Testes herdados da versão D: verificam o percurso por defeito. Sem âmbito (falha do modelo),
# a versão alinhada comporta-se como a D. O âmbito tem testes próprios em test_ambito.py.
_SEM_AMBITO = patch("src.rag.decidir_ambito", return_value=None)


def setUpModule():
    _SEM_AMBITO.start()


def tearDownModule():
    _SEM_AMBITO.stop()

from PIL import Image

from estudo.config import carregar_config
from src.imagem import Visual
from src.rag import Parte, Resposta, historico_util, responder


def historico_visual():
    visual = Visual(motor="VLM", estado="ok", classe="esca", confianca=0.85, descricao="Manchas na folha.")
    return [
        {"pergunta": "Que doença tem esta folha?", "modo": "vlm_rag", "com_foto": True, "resposta": Resposta(
            estado="resposta", texto="Hipótese de esca.", visual=visual,
        ).model_dump()},
    ]


PASSAGEM = {
    "id": "D06:2:1", "doc": "D06", "pagina": 2, "data": "2014", "contexto": "Portugal",
    "titulo": "Documento de ensaio sobre esca", "entidade": "Ensaio",
    "url": "https://example.org/ensaio.pdf", "texto": "O documento descreve a prevenção da esca.",
    "similaridade": 0.8,
}


class ContextoTest(unittest.TestCase):
    def test_seguimento_sem_hipotese_visual_pesquisa_a_pergunta_escrita(self):
        for estado in ("incerta", "rejeitada"):
            visual = Visual(motor="VLM", estado=estado, classe="esca" if estado == "incerta" else None)
            anterior = {
                "pergunta": "Que doença tem esta folha?", "modo": "vlm_rag", "com_foto": True,
                "resposta": Resposta(estado="recusa" if estado == "incerta" else "imagem_rejeitada",
                                     texto="A fotografia não permitiu identificar a doença.", visual=visual).model_dump(),
            }
            with self.subTest(estado=estado), \
                    patch("src.rag.recuperar", return_value=[]) as pesquisa, patch("src.rag.analisar_vlm") as analisar:
                resposta = responder("Como intervir?", "vlm_rag", [anterior])
            self.assertEqual((resposta.estado, resposta.motivo), ("recusa", "similaridade"))
            self.assertEqual(pesquisa.call_args.args[1], "Como intervir?")
            analisar.assert_not_called()

    def test_turno_sem_foto_no_caso_visual_herda_a_hipotese_sem_chamar_o_modelo(self):
        with patch("src.rag.conversar") as modelo, \
                patch("src.rag.recuperar", return_value=[]) as pesquisa, patch("src.rag.analisar_vlm") as analisar:
            responder("Como resolver?", "vlm_rag", historico_visual())
        self.assertEqual(pesquisa.call_args.args[1], "Como resolver? Esca (doença do lenho da videira)")
        modelo.assert_not_called()
        analisar.assert_not_called()

    def test_hipotese_de_outro_modo_nao_passa_ao_turno_seguinte(self):
        with patch("src.rag.recuperar", return_value=[]) as pesquisa:
            responder("Como resolver?", "llm_cnn_rag", historico_visual())
        self.assertEqual(pesquisa.call_args.args[1], "Como resolver?")

    def test_descricao_vlm_vai_para_a_geracao_e_fica_fora_da_pesquisa(self):
        visual = Visual(motor="VLM", estado="ok", classe="esca", descricao="Manchas entre as nervuras.")
        with patch("src.rag.analisar_vlm", return_value=visual), \
                patch("src.rag.recuperar", return_value=[PASSAGEM]) as pesquisa, \
                patch("src.rag.gerar_partes", return_value=([Parte(PASSAGEM["texto"], [1])], "")) as gerar:
            responder("Que doença tem esta folha?", "vlm_rag", imagem=Image.new("RGB", (20, 20)))
        self.assertEqual(pesquisa.call_args.args[1], "Que doença tem esta folha? Esca (doença do lenho da videira)")
        self.assertIn("Manchas entre as nervuras.", str(gerar.call_args.args[1][-1].content))

    def test_novo_envio_isola_o_contexto_da_fotografia_anterior(self):
        pergunta = "E nesta folha?"
        visual = Visual(motor="VLM", estado="ok", classe="black_rot")
        with patch("src.rag.analisar_vlm", return_value=visual), \
                patch("src.rag.recuperar", return_value=[PASSAGEM]) as pesquisar, \
                patch("src.rag.gerar_partes", return_value=([Parte(PASSAGEM["texto"], [1])], "")) as gerar:
            resposta = responder(pergunta, "vlm_rag", historico_visual(), Image.new("RGB", (20, 20)))
        self.assertEqual(resposta.estado, "resposta")
        self.assertNotIn("Esca", pesquisar.call_args.args[1])
        self.assertIn("black rot", pesquisar.call_args.args[1])
        self.assertEqual(len(gerar.call_args.args[1]), 2)

    def test_reutilizacao_mantem_o_caso_e_rejeicao_de_novo_envio_fecha_o_anterior(self):
        historico = historico_visual()
        reutilizada = {**historico[0], "com_foto": True, "nova_foto": False}
        historico.append(reutilizada)
        self.assertEqual(historico_util(historico, 6), historico)
        rejeitada = {"com_foto": True, "nova_foto": True, "resposta": {"estado": "imagem_rejeitada"}}
        self.assertEqual(historico_util([*historico, rejeitada], 6), [])

    def test_historico_respeita_o_limite_de_turnos(self):
        seguimento = {"pergunta": "E depois?", "resposta": {"estado": "resposta"}}
        historico = [*historico_visual(), *([seguimento] * 6)]
        self.assertEqual(historico_util(historico, 6), [seguimento] * 6)

    def test_envio_so_com_fotografia_passa_pela_analise_e_pode_ser_rejeitado(self):
        imagem = Image.new("RGB", (20, 20))
        for modo in ("llm_cnn", "llm_cnn_rag", "vlm", "vlm_rag"):
            motor = "VLM" if modo.startswith("vlm") else "CNN"
            visual = Visual(motor=motor, estado="rejeitada")
            analisador = "analisar_vlm" if motor == "VLM" else "analisar_cnn"
            with self.subTest(modo=modo), \
                    patch(f"src.rag.{analisador}", return_value=visual) as analisar, \
                    patch("src.rag.recuperar") as pesquisar, patch("src.rag.gerar_partes") as gerar:
                resposta = responder("", modo, imagem=imagem)
                self.assertEqual(resposta.estado, "imagem_rejeitada")
                analisar.assert_called_once()
                pesquisar.assert_not_called()
                gerar.assert_not_called()

    def test_pedidos_equivalentes_com_anexo_passam_pela_mesma_analise(self):
        imagem = Image.new("RGB", (20, 20))
        carro = Visual(motor="CNN", estado="rejeitada", descricao="A imagem não foi reconhecida.")
        folha = Visual(motor="CNN", estado="ok", classe="esca")
        with patch("src.rag.conversar") as modelo, \
                patch("src.rag.analisar_cnn", side_effect=[carro, carro, folha]) as analisar, \
                patch("src.rag.recuperar", return_value=[]) as pesquisa:
            rejeitada = responder("Que doença é esta?", "llm_cnn_rag", imagem=imagem)
            outra_rejeitada = responder("Qual a doença aqui?", "llm_cnn_rag", imagem=imagem)
            resposta = responder("E esta?", "llm_cnn_rag", imagem=imagem)
        modelo.assert_not_called()
        self.assertEqual(analisar.call_count, 3)
        self.assertEqual(rejeitada.estado, outra_rejeitada.estado)
        self.assertEqual(outra_rejeitada.estado, "imagem_rejeitada")
        pesquisa.assert_called_once()
        self.assertEqual(pesquisa.call_args.args[1], "E esta? Esca (doença do lenho da videira)")
        self.assertEqual(resposta.motivo, "similaridade")
        self.assertIn("Hipótese visual: Esca", resposta.texto)
        self.assertEqual(resposta.fontes, [])

    def test_corte_decide_a_recusa_e_a_geracao_recebe_as_mesmas_passagens_que_sem_corte(self):
        forte = {**PASSAGEM, "id": "forte", "similaridade": 0.95}
        fracas = [{**PASSAGEM, "id": f"fraca-{n}", "similaridade": 0.3} for n in range(4)]
        for recuperadas, esperado in (([forte, *fracas], "resposta"), (fracas, "recusa")):
            candidatos_por_modo = {}
            for modo in ("llm_rag_sem_limiar", "llm_cnn_rag"):
                with self.subTest(modo=modo, esperado=esperado), \
                        patch("src.rag.recuperar", return_value=recuperadas), \
                        patch("src.rag.gerar_partes", return_value=([Parte("Uma resposta.", [1])], "")) as gerar:
                    resposta = responder("Como tratar a esca?", modo, config=carregar_config(modo))
                    if modo == "llm_cnn_rag":
                        self.assertEqual(resposta.estado, esperado)
                    if gerar.called:
                        candidatos_por_modo[modo] = gerar.call_args.args[2]
            if esperado == "resposta":
                self.assertEqual(len(candidatos_por_modo["llm_cnn_rag"]), 5)
                self.assertEqual(candidatos_por_modo["llm_cnn_rag"], candidatos_por_modo["llm_rag_sem_limiar"])
            else:
                self.assertNotIn("llm_cnn_rag", candidatos_por_modo)

    def test_falta_de_fontes_continua_a_causar_recusa(self):
        with patch("src.rag.recuperar", return_value=[]):
            resposta = responder("Como tratar a esca?", "vlm_rag")
        self.assertEqual(resposta.estado, "recusa")
        self.assertEqual(resposta.motivo, "similaridade")

    def test_hipotese_visual_e_separada_das_citacoes_documentais(self):
        visual = Visual(motor="VLM", estado="ok", classe="esca", confianca=0.85, descricao="Manchas na folha.")
        with patch("src.rag.analisar_vlm", return_value=visual), \
                patch("src.rag.recuperar", return_value=[PASSAGEM]), \
                patch("src.rag.gerar_partes", return_value=([Parte("Informação documental de ensaio.", [1])], "")):
            resposta = responder("Que doença tem esta folha?", "vlm_rag", imagem=Image.new("RGB", (20, 20)))
        self.assertIn("Hipótese visual: Esca", resposta.partes[0]["texto"])
        self.assertEqual(resposta.partes[0]["fontes"], [])
        self.assertEqual(resposta.partes[0]["origem"], "nota_visual")
        self.assertNotIn("origem", resposta.partes[1])
        self.assertEqual(resposta.partes[1]["fontes"], ["D06:2"])

    def test_recusa_visual_explica_limite_da_identificacao(self):
        visual = Visual(motor="VLM", estado="ok", classe="esca", confianca=0.85)
        casos = (
            ("vlm", "geracao", "Não tenho informação suficiente para responder com segurança."),
            ("vlm_rag", "geracao", "Não encontro no corpus uma fonte"),
            ("vlm_rag", "formato", "Não consegui produzir uma resposta válida"),
        )
        for modo, motivo, mensagem in casos:
            with self.subTest(modo=modo, motivo=motivo), \
                    patch("src.rag.analisar_vlm", return_value=visual), \
                    patch("src.rag.recuperar", return_value=[PASSAGEM]) as pesquisar, \
                    patch("src.rag.gerar_partes", return_value=([], motivo)):
                resposta = responder("Que doença tem esta folha?", modo, imagem=Image.new("RGB", (20, 20)))
                self.assertEqual(pesquisar.call_count, int(modo == "vlm_rag"))
                self.assertEqual(resposta.estado, "recusa")
                self.assertEqual(resposta.motivo, motivo)
                self.assertTrue(resposta.texto.startswith("Hipótese visual: Esca (doença do lenho da videira)."))
                self.assertIn(mensagem, resposta.texto)
                self.assertEqual(resposta.fontes, [])


if __name__ == "__main__":
    unittest.main()
