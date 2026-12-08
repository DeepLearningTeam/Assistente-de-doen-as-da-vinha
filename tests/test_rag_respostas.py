"""Respostas completas e reparação limitada sem inventar citações."""
import unittest
from unittest.mock import patch

# Testes herdados da versão D: verificam o percurso por defeito. Sem âmbito (falha do modelo),
# a versão alinhada comporta-se como a D. O âmbito tem testes próprios em test_ambito.py.
_SEM_AMBITO = patch("src.rag.decidir_ambito", return_value=None)


def setUpModule():
    _SEM_AMBITO.start()


def tearDownModule():
    _SEM_AMBITO.stop()

from estudo.config import carregar_config
from src.rag import (
    GeracaoDocumental, Parte, Resposta,
    gerar_partes, mensagens_resposta, responder,
)


PERGUNTA = "Quais são as doenças da videira?"
PASSAGEM = {
    "id": "D01:1:1", "doc": "D01", "pagina": 1, "data": "2020", "contexto": "Portugal",
    "titulo": "Documento de ensaio", "entidade": "Ensaio", "url": "https://example.org/ensaio.pdf",
    "texto": "Este documento apresenta exemplos de doenças.", "similaridade": 0.8,
}


class RespostasTest(unittest.TestCase):
    def test_introducao_sem_lista_nao_e_resposta_valida(self):
        config = carregar_config("llm_cnn")
        for texto in ("Alguns exemplos incluem:", "Exemplos:\n-", "Exemplos:\n1."):
            geracao = GeracaoDocumental(resposta=[Parte(texto, [0])])
            with self.subTest(texto=texto), patch("src.rag.conversar", return_value=geracao):
                partes, motivo = gerar_partes(config, [], {}, None)
            self.assertEqual(partes, [])
            self.assertEqual(motivo, "incompleta")

    def test_texto_documental_sem_citacao_e_diferente_de_sem_fonte(self):
        config = carregar_config("llm_cnn_rag")
        with patch("src.rag.conversar", return_value=GeracaoDocumental(resposta=[Parte("Há vários exemplos.", [0])])):
            _, motivo = gerar_partes(config, [], {1: PASSAGEM}, None)
        self.assertEqual(motivo, "citacoes_ausentes")
        with patch("src.rag.conversar", return_value=GeracaoDocumental(resposta=[])):
            _, motivo = gerar_partes(config, [], {1: PASSAGEM}, None)
        self.assertEqual(motivo, "geracao")

    def test_exige_citacao_valida_em_cada_parte(self):
        config = carregar_config("llm_cnn_rag")
        casos = (
            ([Parte("Primeira afirmação.", [1]), Parte("Segunda afirmação.", [0])], "citacoes_ausentes"),
            ([Parte("Primeira afirmação.", [1]), Parte("Segunda afirmação.", [2])], "citacoes_invalidas"),
            ([Parte("Exemplos de doenças:", [1])], "incompleta"),
        )
        for blocos, esperado in casos:
            geracao = GeracaoDocumental(resposta=blocos)
            with self.subTest(blocos=blocos), patch("src.rag.conversar", return_value=geracao):
                partes, motivo = gerar_partes(config, [], {1: PASSAGEM, 3: PASSAGEM}, None)
                self.assertEqual(partes, [])
                self.assertEqual(motivo, esperado)

    def test_abreviaturas_e_titulos_sao_preservados_em_todos_os_modos(self):
        for modo in ("llm_cnn", "llm_rag_sem_limiar", "llm_cnn_rag", "vlm", "vlm_rag"):
            config = carregar_config(modo)
            fontes = {1: PASSAGEM} if config.rag else {}
            texto = "O manual «Manejo integrado das doenças da videira» inclui a Fig. 2."
            parte = Parte(texto, [1] if config.rag else [0])
            with self.subTest(modo=modo), patch(
                "src.rag.conversar", return_value=GeracaoDocumental(resposta=[parte]),
            ):
                self.assertEqual(gerar_partes(config, [], fontes, None), ([Parte(texto, [1] if config.rag else [])], ""))

    def test_endereco_sem_rag_e_tratado_como_texto(self):
        texto = "O site indicado é https://example.org."
        geracao = GeracaoDocumental(resposta=[Parte(texto, [0])])
        with patch("src.rag.conversar", return_value=geracao):
            self.assertEqual(gerar_partes(carregar_config("llm_cnn"), [], {}, None), ([Parte(texto, [])], ""))
            self.assertEqual(gerar_partes(carregar_config("llm_cnn_rag"), [], {1: PASSAGEM}, None), ([], "formato"))

    def test_abreviatura_de_pagina_nao_divide_afirmacao(self):
        config = carregar_config("llm_cnn_rag")
        parte = Parte("A descrição consta da pág. 5 do manual.", [1])
        with patch("src.rag.conversar", return_value=GeracaoDocumental(resposta=[parte])):
            self.assertEqual(gerar_partes(config, [], {1: PASSAGEM}, None), ([parte], ""))

    def test_citacoes_locais_aceitam_indices_retidos_e_so_se_aplicam_com_rag(self):
        geracao = GeracaoDocumental(resposta=[Parte("Exemplo de ensaio.", [1, 3])])
        with patch("src.rag.conversar", return_value=geracao):
            self.assertEqual(gerar_partes(carregar_config("llm_cnn_rag"), [], {1: PASSAGEM, 3: PASSAGEM}, None),
                             ([Parte("Exemplo de ensaio.", [1, 3])], ""))
            self.assertEqual(gerar_partes(carregar_config("llm_cnn"), [], {}, None),
                             ([Parte("Exemplo de ensaio.", [])], ""))

    def test_texto_longo_dentro_do_esquema_e_aceite(self):
        textos = [f"Exemplo {i} " + ("teste " * 56).strip() + "." for i in range(8)]
        geracao = GeracaoDocumental(resposta=[Parte(texto, [0]) for texto in textos])
        with patch("src.rag.conversar", return_value=geracao):
            partes, motivo = gerar_partes(carregar_config("llm_cnn"), [], {}, None)
        self.assertEqual(motivo, "")
        self.assertEqual([p.texto for p in partes], textos)

    def test_repeticoes_literais_reunem_citacoes_na_primeira_ocorrencia(self):
        primeira = "O documento descreve a esca."
        segunda = "O manual aborda a esca."
        passagens = [PASSAGEM, {**PASSAGEM, "id": "D02:2:1", "doc": "D02", "pagina": 2}]
        for modo in ("llm_cnn_rag", "vlm"):
            com_rag = modo == "llm_cnn_rag"
            geracao = GeracaoDocumental(resposta=[
                Parte(primeira, [1] if com_rag else [0]),
                Parte(segunda, [1] if com_rag else [0]),
                Parte(primeira, [2, 1] if com_rag else [0]),
            ])
            with self.subTest(modo=modo), patch("src.rag.recuperar", return_value=passagens), \
                    patch("src.rag.conversar", return_value=geracao):
                resposta = responder(PERGUNTA, modo)
                self.assertEqual(resposta.texto, f"{primeira}\n\n{segunda}")
                self.assertEqual([p["trechos"] for p in resposta.partes],
                                 [["D01:1:1", "D02:2:1"], ["D01:1:1"]] if com_rag else [[], []])
                self.assertEqual([p["fontes"] for p in resposta.partes],
                                 [["D01:1", "D02:2"], ["D01:1"]] if com_rag else [[], []])

    def test_resposta_incompleta_e_reparada_uma_vez(self):
        with patch("src.rag.gerar_partes", side_effect=[
            ([], "incompleta"), ([Parte("Exemplos completos de ensaio.", [])], ""),
        ]) as gerar:
            resposta = responder("Quais são as doenças?", "llm_cnn")
        self.assertEqual(resposta.estado, "resposta")
        self.assertEqual(resposta.texto, "Exemplos completos de ensaio.")
        self.assertEqual(gerar.call_count, 2)
        self.assertEqual(gerar.call_args.kwargs["etapa"], "completar_resposta")

    def test_reparacao_nao_repete_indefinidamente_nem_publica_fragmento(self):
        with patch("src.rag.gerar_partes", return_value=([], "incompleta")) as gerar:
            resposta = responder("Quais são as doenças?", "llm_cnn")
        self.assertEqual(resposta.estado, "recusa")
        self.assertEqual(resposta.motivo, "incompleta")
        self.assertEqual(gerar.call_count, 2)
        self.assertNotIn("fontes consultadas", resposta.texto)

    def test_citacoes_em_falta_sao_reparadas(self):
        with patch("src.rag.recuperar", return_value=[PASSAGEM]), \
                patch("src.rag.gerar_partes", side_effect=[
                    ([], "citacoes_ausentes"), ([Parte("Este documento apresenta exemplos de doenças.", [1])], ""),
                ]):
            resposta = responder("Quais são as doenças?", "llm_cnn_rag")
        self.assertEqual(resposta.estado, "resposta")
        self.assertEqual(resposta.fontes[0]["doc"], "D01")

    def test_pergunta_textual_e_enviada_uma_vez(self):
        pergunta = "Quando ocorre a vindima?"
        mensagens = mensagens_resposta(carregar_config("llm_cnn"), pergunta, [], None, None, {})
        self.assertEqual(mensagens[-1].content.count(pergunta), 1)
        self.assertNotIn("A CNN fornece", mensagens[0].content)

    def test_mencao_incidental_a_um_ato_ausente_nao_bloqueia_pesquisa(self):
        pergunta = "Quando se poda a vinha? Mencionei a Circular 999/2025 noutro assunto."
        with patch("src.rag.conversar") as modelo, \
                patch("src.rag.recuperar", return_value=[]) as pesquisa:
            resposta = responder(pergunta, "llm_cnn_rag")
        modelo.assert_not_called()
        self.assertEqual(pesquisa.call_args.args[1], pergunta)
        self.assertEqual(resposta.motivo, "similaridade")

    def test_sem_ambito_o_historico_nao_segue_para_a_geracao_nem_altera_a_pesquisa(self):
        anterior = {"pergunta": "Que doença tem esta folha?", "modo": "vlm", "resposta": Resposta(
            estado="resposta", texto="Hipótese anterior.",
        ).model_dump()}
        pergunta = "Quais são as diferentes doenças na viticultura?"
        with patch("src.rag.conversar") as modelo, \
                patch("src.rag.recuperar", return_value=[PASSAGEM]) as pesquisa, \
                patch("src.rag.gerar_partes", return_value=([Parte("Exemplos de ensaio.", [1])], "")) as gerar:
            responder(pergunta, "llm_cnn_rag", [anterior])
        modelo.assert_not_called()
        self.assertEqual(pesquisa.call_args.args[1], pergunta)
        # Sem decisão do âmbito, a mensagem é tratada como pergunta autónoma: sistema e pedido atual.
        mensagens = gerar.call_args.args[1]
        self.assertEqual(len(mensagens), 2)
        self.assertNotIn("Que doença tem esta folha?", str(mensagens[-1].content))

if __name__ == "__main__":
    unittest.main()
