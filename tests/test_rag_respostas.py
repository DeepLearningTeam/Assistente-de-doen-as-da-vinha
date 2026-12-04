"""Respostas completas e reparação limitada sem inventar citações."""
import json
import unittest
from unittest.mock import patch

from estudo.config import carregar_config
from src.rag import (
    Ambito, GeracaoDocumental, Parte, Resposta, Verificacao, confirmar_suporte,
    gerar_partes, mensagens_resposta, responder,
)


AMBITO = Ambito(tema="viticultura", seguimento=False, consulta="Quais são as doenças da videira?")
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

    def test_equivalencias_numericas_chegam_a_verificacao_documental(self):
        fonte = {**PASSAGEM, "texto": "O intervalo é de 48 horas."}
        config = carregar_config("llm_cnn_rag")
        for dias, suportada in ((2, True), (3, False)):
            partes = [Parte(f"O intervalo é de {dias} dias.", [1])]
            with self.subTest(dias=dias), patch(
                "src.rag.conversar", return_value=Verificacao(suportada=suportada),
            ) as verificar:
                resultado = confirmar_suporte(config, "Qual é o intervalo?", "", partes, {1: fonte}, None)
            verificar.assert_called_once()
            self.assertEqual(resultado, suportada)
            associacao, = json.loads(verificar.call_args.args[1][-1].content)["afirmacoes"]
            self.assertIn(f"{dias * 24} horas", associacao["afirmacao"])
            self.assertIn("48 horas", associacao["excertos_citados"][0]["excerto"])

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
            with self.subTest(modo=modo), patch("src.rag.decidir_ambito", return_value=AMBITO), \
                    patch("src.rag.recuperar", return_value=passagens), \
                    patch("src.rag.conversar", return_value=geracao), \
                    patch("src.rag.confirmar_suporte", return_value=True):
                resposta = responder(AMBITO.consulta, modo)
                self.assertEqual(resposta.texto, f"{primeira}\n\n{segunda}")
                self.assertEqual([p["trechos"] for p in resposta.partes],
                                 [["D01:1:1", "D02:2:1"], ["D01:1:1"]] if com_rag else [[], []])
                self.assertEqual([p["fontes"] for p in resposta.partes],
                                 [["D01:1", "D02:2"], ["D01:1"]] if com_rag else [[], []])

    def test_resposta_incompleta_e_reparada_uma_vez(self):
        with patch("src.rag.decidir_ambito", return_value=AMBITO), patch("src.rag.gerar_partes", side_effect=[
            ([], "incompleta"), ([Parte("Exemplos completos de ensaio.", [])], ""),
        ]) as gerar:
            resposta = responder("Quais são as doenças?", "llm_cnn")
        self.assertEqual(resposta.estado, "resposta")
        self.assertEqual(resposta.texto, "Exemplos completos de ensaio.")
        self.assertEqual(gerar.call_count, 2)
        self.assertEqual(gerar.call_args.kwargs["etapa"], "completar_resposta")

    def test_reparacao_nao_repete_indefinidamente_nem_publica_fragmento(self):
        with patch("src.rag.decidir_ambito", return_value=AMBITO), \
                patch("src.rag.gerar_partes", return_value=([], "incompleta")) as gerar:
            resposta = responder("Quais são as doenças?", "llm_cnn")
        self.assertEqual(resposta.estado, "recusa")
        self.assertEqual(resposta.motivo, "incompleta")
        self.assertEqual(gerar.call_count, 2)
        self.assertNotIn("fontes consultadas", resposta.texto)

    def test_citacoes_em_falta_sao_reparadas_e_verificadas(self):
        with patch("src.rag.decidir_ambito", return_value=AMBITO), \
                patch("src.rag.recuperar", return_value=[PASSAGEM]), \
                patch("src.rag.gerar_partes", side_effect=[
                    ([], "citacoes_ausentes"), ([Parte("Este documento apresenta exemplos de doenças.", [1])], ""),
                ]), patch("src.rag.confirmar_suporte", return_value=True) as verificar:
            resposta = responder("Quais são as doenças?", "llm_cnn_rag")
        self.assertEqual(resposta.estado, "resposta")
        self.assertEqual(resposta.fontes[0]["doc"], "D01")
        verificar.assert_called_once()

    def test_pergunta_textual_igual_a_consulta_e_enviada_uma_vez(self):
        pergunta = "Quando ocorre a vindima?"
        mensagens = mensagens_resposta(carregar_config("llm_cnn"), pergunta, [], None, None, {},
                                       consulta=pergunta)
        self.assertEqual(mensagens[-1].content.count(pergunta), 1)
        self.assertNotIn("A CNN fornece", mensagens[0].content)

    def test_mencao_incidental_a_um_ato_ausente_nao_bloqueia_pesquisa(self):
        pergunta = "Quando se poda a vinha? Mencionei a Circular 999/2025 noutro assunto."
        ambito = AMBITO.model_copy(update={"consulta": "Quando se poda a vinha?", "correcao": "Circular 999/2025"})
        with patch("src.rag.conversar", return_value=ambito), \
                patch("src.rag.recuperar", return_value=[]) as pesquisa:
            resposta = responder(pergunta, "llm_cnn_rag")
        pesquisa.assert_called_once()
        self.assertEqual(resposta.motivo, "similaridade")

    def test_interacao_social_responde_sem_geracao_tecnica(self):
        ambito = Ambito(tema="social", seguimento=False, consulta="")
        with patch("src.rag.conversar", return_value=ambito) as modelo, \
                patch("src.rag.recuperar") as pesquisa:
            resposta = responder("O chat funciona?", "llm_cnn_rag")
        modelo.assert_called_once()
        pesquisa.assert_not_called()
        self.assertEqual((resposta.estado, resposta.texto), ("social", "Ao dispor."))

    def test_pergunta_autonoma_nao_reutiliza_resposta_visual_anterior(self):
        anterior = {"pergunta": "Que doença tem esta folha?", "modo": "vlm", "resposta": Resposta(
            estado="resposta", texto="Hipótese anterior que não pertence à pergunta geral.",
        ).model_dump()}
        with patch("src.rag.decidir_ambito", return_value=AMBITO), patch("src.rag.gerar_partes", return_value=(
            [Parte("Exemplos de ensaio.", [])], "",
        )) as gerar:
            responder("Quais são as diferentes doenças na viticultura?", "llm_cnn", [anterior])
        self.assertEqual(len(gerar.call_args.args[1]), 2)

    def test_pergunta_geral_nao_passa_a_seguimento_por_existir_historico(self):
        historico = [{"pergunta": "Que doença tem esta folha?", "modo": "vlm_rag", "resposta": Resposta(
            estado="resposta", texto="Hipótese anterior de esca.",
        ).model_dump()}]
        casos = (
            ("Como posso reconhecer sintomas de míldio nas folhas da videira?", False),
            ("Que sinais nas folhas são típicos do oídio?", True),
        )
        for pergunta, falso_seguimento in casos:
            ambito = AMBITO.model_copy(update={"consulta": pergunta, "seguimento": falso_seguimento})
            decisoes = [ambito]
            if falso_seguimento:
                decisoes.append(ambito.model_copy(update={"tema": "imagem"}))
            partes = [Parte("Descrição dos sinais de ensaio.", [1])]
            with self.subTest(pergunta=pergunta), patch("src.rag.conversar", side_effect=decisoes) as modelo, \
                    patch("src.rag.recuperar", return_value=[PASSAGEM]) as pesquisa, \
                    patch("src.rag.gerar_partes", return_value=(partes, "")) as gerar, \
                    patch("src.rag.confirmar_suporte", return_value=True):
                resultado = responder(pergunta, "llm_cnn_rag", historico)
            self.assertEqual(resultado.estado, "resposta")
            pedidos = [json.loads(c.args[1][-1].content) for c in modelo.call_args_list]
            self.assertEqual([len(p["turnos_anteriores"]) for p in pedidos], [0, 1] if falso_seguimento else [0])
            self.assertEqual(pesquisa.call_args.args[1], pergunta)
            self.assertEqual(len(gerar.call_args.args[1]), 2)


if __name__ == "__main__":
    unittest.main()
