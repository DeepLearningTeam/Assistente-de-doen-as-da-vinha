"""Regressões do contexto de fotografia, correção e pergunta de seguimento."""
import json
import unittest
from unittest.mock import patch

from PIL import Image

from src.config import carregar_config
from src.imagem import Visual
from src.rag import (Ambito, ConsultaVisual, Parte, Resposta, SeguimentoVisual, decidir_ambito, historico_util,
                     reformular_consulta_visual, responder)


def consulta_concatenada(config, pedido, hipotese, registo):
    # Substitui a reformulação pelo modelo quando o teste verifica outra etapa.
    return f"{pedido} {hipotese}"


def historico_com_correcao():
    visual = Visual(motor="VLM", estado="ok", classe="esca", confianca=0.85, descricao="Manchas na folha.")
    return [
        {"pergunta": "Que doença tem esta folha?", "modo": "vlm_rag", "resposta": Resposta(
            estado="resposta", texto="Hipótese de esca.", visual=visual,
        ).model_dump()},
        {"pergunta": "Fui confirmar e estás errado. É black rot.", "modo": "vlm_rag", "resposta": Resposta(
            estado="correcao", texto="Vou usar a identificação indicada: black rot.", correcao="black rot",
        ).model_dump()},
    ]


PASSAGEM = {
    "id": "D06:2:1", "doc": "D06", "pagina": 2, "data": "2014", "contexto": "Portugal",
    "titulo": "Documento de ensaio sobre black rot", "entidade": "Ensaio",
    "url": "https://example.org/ensaio.pdf", "texto": "O documento descreve a prevenção de black rot.",
    "similaridade": 0.8,
}
DEPENDENTE = Ambito(tema="dependente", seguimento=True, consulta="")


class ContextoTest(unittest.TestCase):
    def setUp(self):
        self.config = carregar_config("vlm_rag")
        reformulacao = patch("src.rag.reformular_consulta_visual", side_effect=consulta_concatenada)
        reformulacao.start()
        self.addCleanup(reformulacao.stop)

    def test_interpretacao_so_recebe_historico_se_faltar_contexto(self):
        ambito = Ambito(tema="viticultura", seguimento=True, consulta="Como tratar black rot?")
        with patch("src.rag.conversar", side_effect=[DEPENDENTE, ambito]) as modelo:
            resultado = decidir_ambito(self.config, "Como tratar a doença?", historico_com_correcao(), False, None)
        self.assertEqual(resultado.consulta, "Como tratar black rot?")
        pedidos = [json.loads(c.args[1][-1].content) for c in modelo.call_args_list]
        self.assertEqual([len(p["turnos_anteriores"]) for p in pedidos], [0, 2])

    def test_seguimento_curto_pode_herdar_a_acao_depois_de_recusa(self):
        pergunta = "E a esca?"
        contextual = Ambito(tema="viticultura", seguimento=True, consulta="Como se trata a esca?")
        anterior = {"pergunta": "Como se trata o míldio?", "resposta": Resposta(
            estado="recusa", texto="Não consegui produzir uma resposta.", motivo="citacoes_ausentes",
        ).model_dump()}
        with patch("src.rag.conversar", side_effect=[DEPENDENTE, contextual]):
            resultado = decidir_ambito(self.config, pergunta, [anterior], False, None)
        self.assertEqual(resultado.consulta, "Como se trata a esca?")

    def test_seguimento_sem_hipotese_visual_pede_esclarecimento_sem_pesquisa(self):
        for estado in ("incerta", "rejeitada"):
            visual = Visual(motor="VLM", estado=estado, classe="esca" if estado == "incerta" else None)
            anterior = {
                "pergunta": "Que doença tem esta folha?", "modo": "vlm_rag",
                "resposta": Resposta(estado="recusa" if estado == "incerta" else "imagem_rejeitada",
                                     texto="A fotografia não permitiu identificar a doença.", visual=visual).model_dump(),
            }
            with self.subTest(estado=estado), \
                    patch("src.rag.conversar", return_value=SeguimentoVisual(mesma_folha=True)), \
                    patch("src.rag.recuperar") as pesquisa, patch("src.rag.analisar_vlm") as analisar:
                resposta = responder("Como intervir?", "vlm_rag", [anterior])
            self.assertEqual(resposta.estado, "esclarecimento")
            pesquisa.assert_not_called()
            analisar.assert_not_called()

    def test_reformulacao_visual_usa_modelo_do_modo_e_conserva_a_hipotese(self):
        for saida, esperado in (
            ("Como se controla a esca na videira?", "Como se controla a esca na videira?"),
            ("Como resolver?", "Como resolver? Esca"),
            ("", "Como resolver? Esca"),
        ):
            registo = []
            with self.subTest(saida=saida), \
                    patch("src.rag.conversar", return_value=ConsultaVisual(consulta=saida)) as modelo:
                consulta = reformular_consulta_visual(self.config, "Como resolver?", "Esca", registo)
            self.assertEqual(consulta, esperado)
            self.assertIs(modelo.call_args.args[0], self.config)
            self.assertEqual(modelo.call_args.kwargs["etapa"], "consulta_visual")
            self.assertEqual(json.loads(modelo.call_args.args[1][-1].content),
                             {"pedido": "Como resolver?", "hipotese_visual": "Esca"})

    def test_descricao_vlm_vai_para_a_geracao_e_fica_fora_da_pesquisa(self):
        ambito = Ambito(tema="imagem", seguimento=False, consulta="Que doença tem esta folha?")
        visual = Visual(motor="VLM", estado="ok", classe="esca", descricao="Manchas entre as nervuras.")
        fonte = {**PASSAGEM, "titulo": "Documento sobre esca", "texto": "A esca afeta a videira."}
        with patch("src.rag.decidir_ambito", return_value=ambito), \
                patch("src.rag.analisar_vlm", return_value=visual), \
                patch("src.rag.reformular_consulta_visual", return_value="Que sinais da esca se veem?") as reformular, \
                patch("src.rag.recuperar", return_value=[fonte]) as pesquisa, \
                patch("src.rag.gerar_partes", return_value=([Parte(fonte["texto"], [1])], "")) as gerar, \
                patch("src.rag.confirmar_suporte", return_value=True):
            responder(ambito.consulta, "vlm_rag", imagem=Image.new("RGB", (20, 20)))
        self.assertEqual(reformular.call_args.args[1:3], ("Que doença tem esta folha?", "Esca"))
        self.assertEqual(pesquisa.call_args.args[1], "Que sinais da esca se veem?")
        self.assertIn("Manchas entre as nervuras.", str(gerar.call_args.args[1][-1].content))

    def test_pergunta_autonoma_apos_analise_visual_pesquisa_apenas_o_novo_assunto(self):
        pergunta = "Quando se poda a vinha?"
        ambito = Ambito(tema="viticultura", seguimento=False, consulta=pergunta)
        with patch("src.rag.conversar", side_effect=[SeguimentoVisual(mesma_folha=False), ambito]), \
                patch("src.rag.recuperar", return_value=[]) as pesquisa, patch("src.rag.analisar_vlm") as analisar:
            responder(pergunta, "vlm_rag", historico_com_correcao()[:1])
        self.assertEqual(pesquisa.call_args.args[1], pergunta)
        analisar.assert_not_called()

    def test_correcao_e_reconhecida_sem_pesquisa_ou_confirmacao_visual(self):
        ambito = Ambito(tema="viticultura", seguimento=True, consulta="black rot", correcao="black rot")
        with patch("src.rag.decidir_ambito", return_value=ambito), patch("src.rag.recuperar") as pesquisa:
            resposta = responder("Fui confirmar. É black rot.", "vlm_rag", historico_com_correcao()[:1])
        self.assertEqual(resposta.estado, "correcao")
        self.assertEqual(resposta.correcao, "black rot")
        self.assertIn("identificação indicada", resposta.texto)
        self.assertEqual(resposta.fontes, [])
        pesquisa.assert_not_called()
        turno = {"pergunta": "É black rot.", "modo": "vlm_rag", "resposta": resposta.model_dump()}
        self.assertEqual(historico_util([turno], 6), [turno])

    def test_correcao_aceita_nome_equivalente_indicado_na_mensagem(self):
        correcao = Ambito(tema="viticultura", seguimento=False, consulta="black rot", correcao="black rot")
        with patch("src.rag.conversar", side_effect=[SeguimentoVisual(mesma_folha=False), correcao]) as modelo:
            resultado = decidir_ambito(self.config, "É podridão-negra.", historico_com_correcao()[:1], False, None)
        self.assertEqual(resultado.correcao, "black rot")
        self.assertEqual(modelo.call_count, 2)

    def test_seguimento_pesquisa_assunto_corrigido_sem_reusar_visual_antigo(self):
        consulta = "Como tratar a podridão-negra (black rot) na videira?"
        ambito = Ambito(tema="imagem", seguimento=True, consulta=consulta)
        with patch("src.rag.decidir_ambito", return_value=ambito), \
                patch("src.rag.recuperar", return_value=[PASSAGEM]) as pesquisa, \
                patch("src.rag.gerar_partes", return_value=([Parte("O documento descreve a prevenção de black rot.", [1])], "")) as gerar, \
                patch("src.rag.confirmar_suporte", return_value=True):
            resposta = responder("Como tratar a doença que mencionas?", "vlm_rag", historico_com_correcao())
        self.assertEqual(resposta.estado, "resposta")
        self.assertIn("Como tratar a doença que mencionas?", pesquisa.call_args.args[1])
        self.assertIn("black rot", pesquisa.call_args.args[1])
        self.assertNotIn("Esca", resposta.consulta)
        self.assertIn(resposta.consulta, gerar.call_args.args[1][-1].content)
        self.assertNotIn("Hipótese de esca.", "\n".join(m.content for m in gerar.call_args.args[1]))
        self.assertIsNone(resposta.visual)
        self.assertEqual(resposta.fontes[0]["doc"], "D06")

    def test_referencia_ambigua_pede_esclarecimento(self):
        ambito = Ambito(tema="dependente", seguimento=True, consulta="")
        with patch("src.rag.decidir_ambito", return_value=ambito), patch("src.rag.recuperar") as pesquisa:
            resposta = responder("E essa doença?", "vlm_rag", historico_com_correcao())
        self.assertEqual(resposta.estado, "esclarecimento")
        self.assertEqual(resposta.motivo, "referencia_ambigua")
        pesquisa.assert_not_called()

    def test_seguimento_respeita_novo_assunto_apos_correcao_da_folha(self):
        historico = historico_com_correcao()
        pergunta_anterior = "Como se trata o oídio da videira?"
        historico.append({"pergunta": pergunta_anterior, "modo": "vlm_rag", "resposta": Resposta(
            estado="resposta", texto="O tratamento do oídio depende da pressão da doença.",
        ).model_dump()})
        pergunta = "E como se previne?"
        consulta = "Como se previne o oídio da videira?"
        passagem = {**PASSAGEM, "titulo": "Documento de ensaio sobre oídio", "texto": "A prevenção do oídio é descrita."}
        casos = (("vlm_rag", "", consulta), ("vlm_rag", "black rot", consulta), ("vlm", "", consulta),
                 ("vlm_rag", "", pergunta))
        for modo, correcao, consulta_modelo in casos:
            contextual = Ambito(tema="viticultura", seguimento=True, consulta=consulta_modelo,
                                correcao=correcao)
            partes = [Parte(passagem["texto"], [1] if modo == "vlm_rag" else [])]
            with self.subTest(modo=modo, correcao=correcao, consulta=consulta_modelo), \
                    patch("src.rag.conversar", side_effect=[DEPENDENTE, contextual]), \
                    patch("src.rag.recuperar", return_value=[passagem]) as pesquisar, \
                    patch("src.rag.gerar_partes", return_value=(partes, "")) as gerar, \
                    patch("src.rag.confirmar_suporte", return_value=True):
                resposta = responder(pergunta, modo, historico)
                self.assertEqual(resposta.estado, "resposta")
                if modo == "vlm_rag":
                    esperada = (consulta if consulta_modelo != pergunta
                                else f"{pergunta}\nPergunta anterior: {pergunta_anterior}")
                    self.assertEqual(resposta.consulta, esperada)
                    self.assertEqual(pesquisar.call_args.args[1], esperada)
                else:
                    pesquisar.assert_not_called()
                pedido = gerar.call_args_list[0].args[1][-1].content
                self.assertIn(consulta_modelo, pedido)
                self.assertNotIn("black rot", pedido)

    def test_seguimento_com_anexo_ignorado_mantem_historico(self):
        pergunta = "E como se previne?"
        contextual = Ambito(tema="viticultura", seguimento=True, consulta="Como prevenir black rot?")
        with patch("src.rag.conversar", side_effect=[DEPENDENTE, contextual]) as classificar, \
                patch("src.rag.analisar_vlm") as analisar, \
                patch("src.rag.recuperar", return_value=[PASSAGEM]) as pesquisar, \
                patch("src.rag.gerar_partes", return_value=([Parte(PASSAGEM["texto"], [1])], "")) as gerar, \
                patch("src.rag.confirmar_suporte", return_value=True):
            resposta = responder(pergunta, "vlm_rag", historico_com_correcao(), Image.new("RGB", (20, 20)))
        pedidos = [json.loads(c.args[1][-1].content) for c in classificar.call_args_list]
        self.assertEqual([p["fotografia"] for p in pedidos], ["nova", "nova"])
        self.assertEqual([len(p["turnos_anteriores"]) for p in pedidos], [0, 2])
        self.assertEqual(resposta.estado, "resposta")
        self.assertIsNone(resposta.visual)
        analisar.assert_not_called()
        self.assertIn("black rot", pesquisar.call_args.args[1])
        self.assertIsInstance(gerar.call_args.args[1][-1].content, str)

    def test_reutilizacao_e_seguimento_pesquisam_o_assunto_corrigido(self):
        historico = historico_com_correcao()
        imagem = Image.new("RGB", (20, 20))
        visual = Visual(motor="VLM", estado="ok", classe="esca")
        ambito = Ambito(tema="imagem", seguimento=False, consulta="Sinais de esca nesta folha")
        with patch("src.rag.decidir_ambito", side_effect=[ambito, ambito.model_copy(update={"seguimento": True})]), \
                patch("src.rag.analisar_vlm", return_value=visual) as analisar, \
                patch("src.rag.recuperar", return_value=[PASSAGEM]) as pesquisar, \
                patch("src.rag.gerar_partes", return_value=([Parte(PASSAGEM["texto"], [1])], "")) as gerar, \
                patch("src.rag.confirmar_suporte", return_value=True):
            resposta = responder("Voltar a ver esta folha.", "vlm_rag", historico, imagem, nova_foto=False)
            historico.append({"pergunta": "Voltar a ver esta folha.", "modo": "vlm_rag", "nova_foto": False,
                             "com_foto": True, "resposta": resposta.model_dump()})
            seguimento = responder("E como se previne?", "vlm_rag", historico)
        analisar.assert_called_once()
        for chamada in pesquisar.call_args_list:
            consulta = chamada.args[1]
            self.assertIn("black rot", consulta)
            self.assertNotIn("esca", consulta.casefold())
        self.assertIn("Hipótese visual: Esca", resposta.partes[0]["texto"])
        self.assertEqual(seguimento.estado, "resposta")
        pedido_com_foto = gerar.call_args_list[0].args[1][-1].content
        self.assertTrue(any(p["type"] == "image_url" for p in pedido_com_foto))
        mensagens = "\n".join(m.content for m in gerar.call_args_list[1].args[1])
        self.assertIn("black rot", mensagens)
        self.assertIn(PASSAGEM["texto"], mensagens)
        self.assertNotIn("esca", mensagens.casefold())

    def test_novo_envio_isola_o_contexto_da_fotografia_anterior(self):
        pergunta = "E nesta folha?"
        ambito = Ambito(tema="imagem", seguimento=True, consulta=pergunta)
        visual = Visual(motor="VLM", estado="ok", classe="esca")
        fonte = {**PASSAGEM, "titulo": "Documento sobre esca", "texto": "A esca afeta a videira."}
        with patch("src.rag.conversar", return_value=ambito) as classificar, \
                patch("src.rag.analisar_vlm", return_value=visual), \
                patch("src.rag.recuperar", return_value=[fonte]) as pesquisar, \
                patch("src.rag.gerar_partes", return_value=([Parte(fonte["texto"], [1])], "")) as gerar, \
                patch("src.rag.confirmar_suporte", return_value=True):
            resposta = responder(pergunta, "vlm_rag", historico_com_correcao(), Image.new("RGB", (20, 20)))
        self.assertEqual(resposta.estado, "resposta")
        classificar.assert_called_once()
        self.assertEqual(json.loads(classificar.call_args.args[1][-1].content)["turnos_anteriores"], [])
        self.assertEqual(pesquisar.call_args.args[1], f"{pergunta} Esca")
        self.assertEqual(len(gerar.call_args.args[1]), 2)

    def test_seguimento_de_nova_fotografia_isola_o_contexto_anterior(self):
        historico = historico_com_correcao()
        historico.append(historico[0])
        consulta = "Como prevenir esca?"
        ambito = Ambito(tema="viticultura", seguimento=True, consulta=consulta)
        with patch("src.rag.decidir_ambito", return_value=ambito) as decidir, \
                patch("src.rag.recuperar", return_value=[]) as pesquisa:
            responder("Como prevenir essa doença?", "vlm_rag", historico)
        self.assertEqual(decidir.call_args.args[2], historico[-1:])
        self.assertEqual(pesquisa.call_args.args[1], consulta)

    def test_reutilizacao_mantem_o_caso_e_rejeicao_de_novo_envio_fecha_o_anterior(self):
        historico = historico_com_correcao()
        reutilizada = {**historico[0], "com_foto": True, "nova_foto": False}
        historico.append(reutilizada)
        self.assertEqual(historico_util(historico, 6), historico)
        rejeitada = {"com_foto": True, "nova_foto": True, "resposta": {"estado": "imagem_rejeitada"}}
        self.assertEqual(historico_util([*historico, rejeitada], 6), [])

    def test_correcao_do_caso_permanece_no_limite_de_historico(self):
        historico = historico_com_correcao()
        seguimento = {"pergunta": "E depois?", "resposta": {"estado": "resposta"}}
        self.assertEqual(historico_util([*historico, *([seguimento] * 6)], 6),
                         [historico[-1], *([seguimento] * 5)])
        self.assertEqual(historico_util([*historico, historico[0], seguimento], 6), [historico[0], seguimento])

    def test_mudanca_de_tema_continua_a_ser_rejeitada(self):
        fora = Ambito(tema="fora", seguimento=False, consulta="Receita de lasanha")
        with patch("src.rag.conversar", return_value=fora) as modelo:
            resultado = decidir_ambito(self.config, "Dá-me uma receita de lasanha.", historico_com_correcao(), False, None)
        self.assertEqual(resultado.tema, "fora")
        modelo.assert_called_once()

    def test_anexo_irrelevante_nao_altera_o_percurso_textual(self):
        pergunta = "Quando se deve podar a videira?"
        ambito = Ambito(tema="viticultura", seguimento=False, consulta=pergunta)
        imagem = Image.new("RGB", (20, 20))
        for modo in ("llm_cnn", "llm_cnn_rag", "vlm", "vlm_rag"):
            config = carregar_config(modo)
            partes = [Parte("Resposta sobre a poda.", [1] if config.rag else [])]
            with self.subTest(modo=modo), \
                    patch("src.rag.conversar", return_value=ambito) as classificar, \
                    patch("src.rag.analisar_cnn") as cnn, patch("src.rag.analisar_vlm") as vlm, \
                    patch("src.rag.recuperar", return_value=[PASSAGEM]) as pesquisar, \
                    patch("src.rag.gerar_partes", return_value=(partes, "")) as gerar, \
                    patch("src.rag.confirmar_suporte", return_value=True):
                sem_foto = responder(pergunta, modo, config=config)
                com_foto = responder(pergunta, modo, imagem=imagem, config=config)
                self.assertEqual(sem_foto, com_foto)
                self.assertEqual(com_foto.estado, "resposta")
                self.assertIsNone(com_foto.visual)
                cnn.assert_not_called()
                vlm.assert_not_called()
                pedidos = [json.loads(c.args[1][-1].content) for c in classificar.call_args_list]
                self.assertEqual([p["fotografia"] for p in pedidos], ["nenhuma", "nova"])
                self.assertEqual(gerar.call_args_list[0].args[1], gerar.call_args_list[1].args[1])
                self.assertIsInstance(gerar.call_args.args[1][-1].content, str)
                self.assertEqual([c.args[1] for c in pesquisar.call_args_list], [pergunta, pergunta] if config.rag else [])

    def test_envio_so_com_fotografia_passa_pela_analise_e_pode_ser_rejeitado(self):
        imagem = Image.new("RGB", (20, 20))
        for modo in ("llm_cnn", "llm_cnn_rag", "vlm", "vlm_rag"):
            motor = "VLM" if modo.startswith("vlm") else "CNN"
            visual = Visual(motor=motor, estado="rejeitada")
            analisador = "analisar_vlm" if motor == "VLM" else "analisar_cnn"
            with self.subTest(modo=modo), patch("src.rag.decidir_ambito") as decidir, \
                    patch(f"src.rag.{analisador}", return_value=visual) as analisar, \
                    patch("src.rag.recuperar") as pesquisar, patch("src.rag.gerar_partes") as gerar:
                resposta = responder("", modo, imagem=imagem)
                self.assertEqual(resposta.estado, "imagem_rejeitada")
                analisar.assert_called_once()
                decidir.assert_not_called()
                pesquisar.assert_not_called()
                gerar.assert_not_called()

    def test_pedidos_equivalentes_com_anexo_passam_pelo_mesmo_ambito_e_analise(self):
        imagem = Image.new("RGB", (20, 20))
        carro = Visual(motor="CNN", estado="rejeitada", descricao="A imagem não foi reconhecida.")
        folha = Visual(motor="CNN", estado="ok", classe="esca")
        ambito = Ambito(tema="imagem", seguimento=False, consulta="Que doença está na foto?")
        with patch("src.rag.conversar", return_value=ambito) as classificar, \
                patch("src.rag.analisar_cnn", side_effect=[carro, carro, folha]) as analisar, \
                patch("src.rag.recuperar", return_value=[]) as pesquisa:
            rejeitada = responder("Que doença é esta?", "llm_cnn_rag", imagem=imagem)
            outra_rejeitada = responder("Qual a doença aqui?", "llm_cnn_rag", imagem=imagem)
            resposta = responder("E esta?", "llm_cnn_rag", imagem=imagem)
        for chamada in classificar.call_args_list:
            self.assertEqual(json.loads(chamada.args[1][-1].content)["fotografia"], "nova")
        self.assertEqual(classificar.call_count, 3)
        self.assertEqual(analisar.call_count, 3)
        self.assertEqual(rejeitada.estado, outra_rejeitada.estado)
        self.assertEqual(outra_rejeitada.estado, "imagem_rejeitada")
        pesquisa.assert_called_once()
        self.assertIn("Esca", pesquisa.call_args.args[1])
        self.assertEqual(resposta.motivo, "similaridade")
        self.assertIn("Hipótese visual: Esca", resposta.texto)
        self.assertEqual(resposta.fontes, [])

    def test_falta_de_fontes_continua_a_causar_recusa(self):
        ambito = Ambito(tema="viticultura", seguimento=True, consulta="Como tratar black rot?")
        with patch("src.rag.decidir_ambito", return_value=ambito), patch("src.rag.recuperar", return_value=[]):
            resposta = responder("Como tratar?", "vlm_rag", historico_com_correcao())
        self.assertEqual(resposta.estado, "recusa")
        self.assertEqual(resposta.motivo, "similaridade")

    def test_afirmacao_sem_suporte_continua_a_ser_rejeitada(self):
        ambito = Ambito(tema="viticultura", seguimento=True, consulta="Como tratar black rot?")
        with patch("src.rag.decidir_ambito", return_value=ambito), \
                patch("src.rag.recuperar", return_value=[PASSAGEM]), \
                patch("src.rag.gerar_partes", return_value=([Parte("Afirmação não sustentada.", [1])], "")), \
                patch("src.rag.confirmar_suporte", return_value=False):
            resposta = responder("Como tratar?", "vlm_rag", historico_com_correcao())
        self.assertEqual(resposta.estado, "recusa")
        self.assertEqual(resposta.motivo, "evidencia_insuficiente")

    def test_hipotese_visual_e_separada_das_citacoes_documentais(self):
        ambito = Ambito(tema="imagem", seguimento=False, consulta="Sinais compatíveis com esca")
        visual = Visual(motor="VLM", estado="ok", classe="esca", confianca=0.85, descricao="Manchas na folha.")
        passagem = {**PASSAGEM, "titulo": "Documento de ensaio sobre esca", "texto": "O documento descreve sintomas de esca."}
        with patch("src.rag.decidir_ambito", return_value=ambito), \
                patch("src.rag.analisar_vlm", return_value=visual), \
                patch("src.rag.recuperar", return_value=[passagem]), \
                patch("src.rag.gerar_partes", return_value=([Parte("Informação documental de ensaio.", [1])], "")) as gerar, \
                patch("src.rag.confirmar_suporte", return_value=True):
            resposta = responder("Que doença tem esta folha?", "vlm_rag", imagem=Image.new("RGB", (20, 20)))
        self.assertIn("Hipótese visual: Esca", resposta.partes[0]["texto"])
        self.assertEqual(resposta.partes[0]["fontes"], [])
        self.assertEqual(resposta.partes[0]["origem"], "nota_visual")
        self.assertNotIn("origem", resposta.partes[1])
        self.assertEqual(resposta.partes[1]["fontes"], ["D06:2"])
        self.assertNotIn("Manchas na folha.", gerar.call_args.args[1][-1].content)

    def test_recusa_visual_explica_limite_da_identificacao(self):
        ambito = Ambito(tema="imagem", seguimento=False, consulta="Que doença tem esta folha?")
        visual = Visual(motor="VLM", estado="ok", classe="esca", confianca=0.85)
        casos = (
            ("vlm", "geracao", "Não tenho informação suficiente para responder com segurança."),
            ("vlm_rag", "geracao", "Não encontro no corpus uma fonte"),
            ("vlm_rag", "formato", "Não consegui produzir uma resposta válida"),
        )
        for modo, motivo, mensagem in casos:
            with self.subTest(modo=modo, motivo=motivo), \
                    patch("src.rag.decidir_ambito", return_value=ambito), \
                    patch("src.rag.analisar_vlm", return_value=visual), \
                    patch("src.rag.recuperar", return_value=[PASSAGEM]) as pesquisar, \
                    patch("src.rag.gerar_partes", return_value=([], motivo)):
                resposta = responder("Que doença tem esta folha?", modo, imagem=Image.new("RGB", (20, 20)))
                self.assertEqual(pesquisar.call_count, int(modo == "vlm_rag"))
                self.assertEqual(resposta.estado, "recusa")
                self.assertEqual(resposta.motivo, motivo)
                self.assertTrue(resposta.texto.startswith("Hipótese visual: Esca."))
                self.assertIn(mensagem, resposta.texto)
                self.assertNotIn("pesquisa documental", resposta.texto)
                self.assertEqual(resposta.fontes, [])

    def test_recusa_visual_quando_documento_ausente_explica_omissao_da_pesquisa(self):
        pergunta = "Segundo o Edital 2/2025, que doença apresenta esta folha?"
        ambito = Ambito(tema="imagem", seguimento=False, consulta=pergunta)
        visual = Visual(motor="VLM", estado="ok", classe="esca", confianca=0.85)
        with patch("src.rag.decidir_ambito", return_value=ambito), \
                patch("src.rag.analisar_vlm", return_value=visual), \
                patch("src.rag.ler_corpus", return_value={}), \
                patch("src.rag.recuperar") as pesquisar:
            resposta = responder(pergunta, "vlm_rag", imagem=Image.new("RGB", (20, 20)))
        pesquisar.assert_not_called()
        self.assertEqual(resposta.estado, "recusa")
        self.assertEqual(resposta.motivo, "documento_ausente")
        self.assertIn("O documento pedido não consta das fontes selecionadas.", resposta.texto)
        self.assertNotIn("pesquisa documental", resposta.texto)


if __name__ == "__main__":
    unittest.main()
