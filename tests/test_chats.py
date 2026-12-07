"""Persistência e investigação de conversas, sem chamadas ao Ollama."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gradio as gr
import httpx
from fastapi import FastAPI
from gradio.state_holder import SessionState
from PIL import Image

from app.app import chat_gradio, criar_app, criar_tema, html_fontes, html_modelos, html_visual
from src import chats, rag
from src.apoio import ErroProjeto
from src.config import carregar_config
from src.imagem import Visual, descodificar_imagem
from src.rag import Resposta, historico_util


def conversa_exemplo():
    fonte = {
        "doc": "D02", "pagina": 6, "data": "2007", "titulo": "Doenças do lenho",
        "entidade": "ADVID", "url": "https://example.org/lenho.pdf", "contexto": "Portugal",
        "excerto": "O fungo entra pelas feridas.",
    }
    resposta = Resposta(
        estado="resposta", texto="Pode entrar pelas feridas de poda.",
        partes=[{"texto": "Pode entrar pelas feridas de poda.", "fontes": ["D02:6"]}], fontes=[fonte],
    ).model_dump()
    return {
        **chats.novo_chat(),
        "turnos": [{
            "pergunta": "Como entra a eutipiose?", "modo": "llm_cnn_rag", "com_foto": False,
            "foto": None, "modelos": {"resposta": "modelo-original:1b"}, "resposta": resposta,
        }],
    }


class PastaConversasTest(unittest.TestCase):
    def setUp(self):
        self.pasta = tempfile.TemporaryDirectory()
        self.addCleanup(self.pasta.cleanup)
        self.patch_pasta = patch.object(chats, "PASTA_CHATS", Path(self.pasta.name))
        self.patch_pasta.start()
        self.addCleanup(self.patch_pasta.stop)


class ConversasTest(PastaConversasTest):
    def test_nome_persiste_ao_renomear_e_continuar(self):
        original = conversa_exemplo()
        original["titulo"] = "  Ensaio   eutipiose  "
        guardado = chats.guardar(original)
        self.assertEqual(chats.abrir(original["id"])["titulo"], "Ensaio eutipiose")
        guardado["titulo"] = "Investigação de novembro"
        guardado["turnos"].append(copy.deepcopy(guardado["turnos"][0]))
        chats.guardar(guardado)
        reaberto = chats.abrir(original["id"])
        self.assertEqual(reaberto["titulo"], "Investigação de novembro")
        self.assertEqual(len(reaberto["turnos"]), 2)
        self.assertEqual(len(list(Path(self.pasta.name).glob("*.json"))), 1)

    def test_nome_automatico_e_conversa_antiga(self):
        chat = conversa_exemplo()
        del chat["titulo"]
        del chat["turnos"][0]["modelos"]
        chat = chats.guardar(chat)
        self.assertEqual(chat["titulo"], chat["turnos"][0]["pergunta"])
        self.assertEqual(chats.registos()[0]["modelos"], "Não registado")

    def test_pesquisa_texto_modo_modelo_e_ficheiro_invalido(self):
        chat = chats.guardar(conversa_exemplo())
        (Path(self.pasta.name) / "invalido.json").write_text("{", encoding="utf-8")
        for termo in ("EUTIPIOSE", "feridas de poda", "LLM + CNN + RAG", "modelo-original:1b"):
            with self.subTest(termo=termo):
                self.assertEqual([r["id"] for r in chats.registos(termo)], [chat["id"]])
        self.assertEqual(chats.registos("inexistente"), [])

    def test_conversa_vazia_e_identificador_invalido(self):
        with self.assertRaises(ErroProjeto):
            chats.guardar(chats.novo_chat())
        with self.assertRaises(ErroProjeto):
            chats.abrir("../fora")

    def test_ultima_foto_nao_recua_depois_de_uma_rejeicao(self):
        turnos = [{"com_foto": True, "foto": "FOTO_A"},
                  {"com_foto": True, "foto": None, "miniatura_chat": "MINIATURA"}, {"com_foto": False}]
        self.assertIsNone(chats.ultima_foto({"turnos": turnos}))

    def test_ultima_foto_aceita_turnos_antigos_e_ignora_seguimento_textual(self):
        turnos = [{"foto": "FOTO_A"}, {"com_foto": True, "foto": None}, {"foto": "FOTO_B"}, {"com_foto": False}]
        self.assertEqual(chats.ultima_foto({"turnos": turnos}), "FOTO_B")
        self.assertIsNone(chats.ultima_foto(chats.novo_chat()))


class InterfaceTest(PastaConversasTest):
    @classmethod
    def setUpClass(cls):
        cls.app = criar_app()
        cls.eventos = {f.fn.__name__: f for f in cls.app.fns.values() if f.fn}

    def test_modelo_corresponde_a_cada_modo(self):
        for modo in ("llm_cnn_rag", "llm_cnn", "vlm", "vlm_rag"):
            with self.subTest(modo=modo):
                config = carregar_config(modo)
                texto = html_modelos(modo)
                self.assertIn(config.modelo, texto)
                self.assertEqual("Embeddings RAG" in texto, config.rag)
                self.assertEqual("CNN:" in texto, config.gerador == "llm")

    def test_painel_visual_avisa_que_os_seguimentos_usam_a_hipotese(self):
        base = {"motor": "CNN", "classe": "esca", "confianca": 0.8, "descricao": "", "probabilidades": {}}
        self.assertIn("iniciar uma nova conversa", html_visual({**base, "estado": "ok"}))
        self.assertNotIn("iniciar uma nova conversa", html_visual({**base, "estado": "incerta"}))
        self.assertNotIn("iniciar uma nova conversa", html_visual({**base, "estado": "rejeitada", "classe": None}))

    def test_painel_sem_citacoes_nao_atribui_pesquisa(self):
        for motivo in ("formato", "documento_ausente"):
            with self.subTest(motivo=motivo):
                painel = html_fontes({"fontes": [], "motivo": motivo})
                self.assertIn("A última resposta não tem citações.", painel)
                self.assertNotIn("pesquisa", painel)

    def test_painel_mostra_passagens_distintas_da_mesma_pagina(self):
        chat = conversa_exemplo()
        turno = chat["turnos"][0]
        fonte = turno["resposta"]["fontes"][0]
        textos = ("O fungo entra pelas feridas.", "A infeção progride pelo lenho.")
        passagens = [{**fonte, "id": f"trecho-{n}", "texto": texto, "similaridade": 0.9}
                     for n, texto in enumerate(textos, 1)]
        partes = [rag.Parte(textos[0], [1]), rag.Parte(textos[1], [2]),
                  rag.Parte("As feridas são pontos de entrada.", [1])]
        with patch.object(rag, "recuperar", return_value=passagens), \
                patch.object(rag, "gerar_partes", return_value=(partes, "")):
            resposta = rag.responder(turno["pergunta"], turno["modo"])
        turno["resposta"] = resposta.model_dump()
        self.assertEqual([f["id"] for f in resposta.fontes], ["trecho-1", "trecho-2"])
        self.assertEqual([p["trechos"] for p in resposta.partes], [["trecho-1"], ["trecho-2"], ["trecho-1"]])
        self.assertEqual([p["fontes"] for p in resposta.partes], [["D02:6"]] * 3)
        painel = html_fontes(turno["resposta"])
        self.assertEqual(painel.count('<article class="fonte">'), 2)
        for texto in textos:
            self.assertIn(texto, painel)
        self.assertEqual(chat_gradio(chat)[-1]["content"].count("#page=6"), 3)

    def test_pais_da_fonte_depende_do_catalogo_e_nao_do_cabecalho(self):
        catalogo = {
            "D08": {"pais_origem": "BR"}, "D02": {"pais_origem": "PT"}, "D19": {"pais_origem": "INT"},
            "D20": {"pais_origem": "ES"}, "D21": {"pais_origem": ""}, "D22": {},
        }
        resposta = conversa_exemplo()["turnos"][0]["resposta"]
        fonte = resposta["fontes"][0]
        casos = {"D08": "BR", "D02": "PT", "D19": "INT", "D20": "ES",
                 "D21": None, "D22": None, "D99": None}
        with patch("app.app.ler_corpus", return_value=catalogo):
            for doc, origem_exibida in casos.items():
                with self.subTest(doc=doc):
                    cabecalho = "Sintomas foliares" if doc == "D08" else "Brasil"
                    painel = html_fontes({**resposta, "fontes": [{**fonte, "doc": doc, "contexto": cabecalho}]})
                    if origem_exibida is None:
                        self.assertNotIn("Fonte:", painel)
                    else:
                        self.assertIn(f"Fonte: {origem_exibida} · Fonte histórica</div>", painel)
                        self.assertEqual(painel.count("Fonte:"), 1)
                    self.assertIn(f"{doc}, p. 6", painel)

    def test_modo_e_modelo_de_cada_resposta_persistem_ao_alternar(self):
        chat = conversa_exemplo()
        segundo = copy.deepcopy(chat["turnos"][0])
        segundo.update(modo="vlm", modelos={"resposta": "modelo-visual:3b"})
        segundo["resposta"].update(estado="recusa", texto="Sem suporte documental.")
        chat["turnos"].append(segundo)
        chat["modo"] = "llm_cnn"
        mensagens = chat_gradio(chats.abrir(chats.guardar(chat)["id"]))
        self.assertIn("Modo: LLM + CNN + RAG", mensagens[1]["content"])
        self.assertIn("modelo-original:1b", mensagens[1]["content"])
        self.assertIn("Modo: VLM", mensagens[3]["content"])
        self.assertIn("modelo-visual:3b", mensagens[3]["content"])
        self.assertNotIn("modelo-visual:3b", mensagens[1]["content"])
        del chat["turnos"][0]["modelos"]
        self.assertIn("Modelo não registado", chat_gradio(chat)[1]["content"])

    def test_enviar_guarda_modelo_e_nome_renomear_e_reabrir(self):
        evento = self.eventos["enviar_turno"]
        chat = {**chats.novo_chat(), "titulo": "Ensaio"}
        resposta = Resposta(estado="resposta", texto="Olá. Como posso ajudar?")
        with patch("app.app.responder", return_value=resposta) as responder:
            resultados = list(evento.fn(chat, "Olá", None, "vlm", False))
        estado = evento.outputs[0]
        guardado = resultados[-1][estado]
        self.assertEqual(guardado["titulo"], "Ensaio")
        self.assertEqual(chats.abrir(guardado["id"]), guardado)
        self.assertEqual(guardado["turnos"][0]["modelos"]["resposta"], carregar_config("vlm").modelo)
        self.assertEqual(responder.call_args.kwargs["config"].modelo, carregar_config("vlm").modelo)
        self.assertEqual(chat["turnos"], [])

        atualizado = self.eventos["aplicar_nome"].fn(guardado, guardado["id"], "Renomeada")
        self.assertEqual(atualizado[estado]["titulo"], "Renomeada")
        self.assertEqual(chats.abrir(guardado["id"])["titulo"], "Renomeada")
        reaberto_lateral = self.eventos["abrir_da_lateral"].fn(guardado["id"])
        self.assertEqual(reaberto_lateral[estado]["titulo"], "Renomeada")
        self.assertEqual(reaberto_lateral[evento.outputs[-1]]["value"], guardado["id"])
        self.assertEqual(reaberto_lateral[self.eventos["abrir_da_lateral"].outputs[-2]], "vlm")

    def test_enviar_distingue_fotografia_nova_de_reutilizacao(self):
        evento = self.eventos["enviar_turno"]
        estado = evento.outputs[0]
        caminho = Path(self.pasta.name) / "foto.png"
        original = Image.new("RGB", (12, 8), "green")
        original.putpixel((0, 0), (255, 0, 0))
        original.save(caminho)
        resposta = Resposta(
            estado="resposta", texto="Hipótese de esca.",
            visual=Visual(motor="VLM", estado="ok", classe="esca", confianca=0.8),
        )
        with patch("app.app.responder", return_value=resposta) as responder:
            exibido = list(evento.fn(chats.novo_chat(), "Que doença é esta?", str(caminho), "vlm", False))[-1]
            envio = exibido[estado]
            list(evento.fn(envio, "E que sinais se veem?", None, "vlm", True))
        self.assertEqual([c.kwargs["nova_foto"] for c in responder.call_args_list], [True, False])
        self.assertEqual([c.args[3].size for c in responder.call_args_list], [(12, 8), (12, 8)])
        turnos = chats.abrir(envio["id"])["turnos"]
        primeira, segunda = [c.args[3].tobytes() for c in responder.call_args_list]
        self.assertEqual(primeira, original.tobytes())
        self.assertEqual(segunda, descodificar_imagem(turnos[0]["foto"]).tobytes())
        self.assertEqual([t["nova_foto"] for t in turnos], [True, False])
        self.assertTrue(all(t["com_foto"] and t["foto"] for t in turnos))
        conversa = evento.outputs[1]
        reaberto = self.eventos["abrir_da_lateral"].fn(envio["id"])
        for resultado in (exibido, reaberto):
            pergunta, foto = conversa.postprocess(resultado[conversa]).root[0].content
            self.assertEqual(pergunta.text, "Que doença é esta?")
            self.assertEqual(foto.component, "image")
            with Image.open(foto.value["path"]) as miniatura:
                self.assertEqual(miniatura.size, original.size)

    def test_fotografia_ignorada_preserva_o_caso_e_impede_reutilizacao(self):
        evento = self.eventos["enviar_turno"]
        estado = evento.outputs[0]
        caminho_a = Path(self.pasta.name) / "folha.png"
        caminho_b = Path(self.pasta.name) / "outra.png"
        Image.new("RGB", (12, 8), "green").save(caminho_a)
        Image.new("RGB", (660, 330), "red").save(caminho_b)
        visual = Resposta(
            estado="resposta", texto="Hipótese de esca.",
            visual=Visual(motor="VLM", estado="ok", classe="esca", confianca=0.8),
        )
        textual = Resposta(estado="resposta", texto="Uma resposta sobre a poda.")
        with patch("app.app.responder", side_effect=[visual, textual, textual]) as responder:
            primeiro = list(evento.fn(chats.novo_chat(), "Que doença é esta?", str(caminho_a), "vlm", False))[-1][estado]
            segundo = list(evento.fn(primeiro, "Quando se poda?", str(caminho_b), "vlm", False))[-1]
            guardado = chats.abrir(segundo[estado]["id"])
            list(evento.fn(guardado, "E como se faz?", None, "vlm", True))

        self.assertIn("A fotografia não foi analisada neste pedido.", segundo[evento.outputs[9]])
        self.assertFalse(segundo[evento.outputs[6]]["visible"])
        self.assertEqual(historico_util(guardado["turnos"], 6), guardado["turnos"])
        ultimo = guardado["turnos"][-1]
        self.assertTrue(ultimo["com_foto"])
        self.assertFalse(ultimo["nova_foto"])
        self.assertIsNone(ultimo["foto"])
        self.assertEqual(descodificar_imagem(ultimo["miniatura_chat"]).size, (220, 110))
        conversa = evento.outputs[1]
        pergunta, miniatura = conversa.postprocess(segundo[conversa]).root[-2].content
        self.assertEqual(pergunta.text, "Quando se poda?")
        self.assertEqual(miniatura.component, "image")
        self.assertIsNone(responder.call_args.args[3])

    def test_fotografia_rejeitada_aparece_ao_reabrir_sem_permitir_reutilizacao(self):
        evento = self.eventos["enviar_turno"]
        caminho = Path(self.pasta.name) / "foto.png"
        Image.new("RGB", (12, 8), "red").save(caminho)
        resposta = Resposta(
            estado="imagem_rejeitada", texto="A fotografia não parece ser de uma folha de videira.",
            visual=Visual(motor="VLM", estado="rejeitada"),
        )
        with patch("app.app.responder", return_value=resposta):
            exibido = list(evento.fn(chats.novo_chat(), "Que doença é esta?", str(caminho), "vlm", False))[-1]
        identificador = exibido[evento.outputs[0]]["id"]
        reaberto = self.eventos["abrir_da_lateral"].fn(identificador)
        self.assertIsNone(chats.ultima_foto(chats.abrir(identificador)))
        self.assertFalse(reaberto[evento.outputs[6]]["visible"])
        conversa = evento.outputs[1]
        pergunta, miniatura = conversa.postprocess(reaberto[conversa]).root[0].content
        self.assertEqual(pergunta.text, "Que doença é esta?")
        self.assertEqual(miniatura.component, "image")

    def test_falha_de_gravacao_preserva_resposta_na_sessao(self):
        evento = self.eventos["enviar_turno"]
        with patch("app.app.responder", return_value=Resposta(estado="social", texto="Olá")), \
                patch.object(chats, "guardar", side_effect=OSError("disco indisponível")):
            resultado = list(evento.fn(chats.novo_chat(), "Olá", None, "vlm", False))[-1]
        self.assertEqual(resultado[evento.outputs[0]]["turnos"][0]["resposta"]["texto"], "Olá")
        self.assertIn("não foi possível guardar", resultado[evento.outputs[9]])

    def test_aplicar_nome_antes_da_primeira_mensagem(self):
        evento = self.eventos["aplicar_nome"]
        resultado = evento.fn(chats.novo_chat(), None, "  Ensaio  inicial  ")
        self.assertEqual(resultado[evento.outputs[0]]["titulo"], "Ensaio inicial")
        self.assertEqual(chats.registos(), [])

    def test_renomear_selecionada_sem_alterar_conversa_aberta(self):
        aberta = chats.guardar({**conversa_exemplo(), "titulo": "Em curso"})
        selecionada = chats.guardar({**conversa_exemplo(), "titulo": "No histórico"})
        escolha = self.eventos["selecionar_nome"]
        self.assertEqual(escolha.fn(selecionada["id"])[escolha.outputs[0]], "No histórico")
        evento = self.eventos["aplicar_nome"]
        resultado = evento.fn(aberta, selecionada["id"], "Novo nome")
        self.assertNotIn(evento.outputs[0], resultado)
        self.assertEqual(chats.abrir(selecionada["id"])["titulo"], "Novo nome")
        self.assertEqual(chats.abrir(selecionada["id"])["turnos"], selecionada["turnos"])
        self.assertEqual(chats.abrir(aberta["id"]), aberta)
        self.assertEqual(resultado[evento.outputs[2]]["value"], selecionada["id"])
        envio = self.eventos["enviar_turno"]
        with patch("app.app.responder", return_value=Resposta(estado="social", texto="Olá")):
            list(envio.fn(aberta, "Olá", None, "vlm", False))
        self.assertEqual(chats.abrir(aberta["id"])["titulo"], "Em curso")
        self.assertEqual(chats.abrir(selecionada["id"])["titulo"], "Novo nome")

    def test_nome_vazio_nao_altera_registo(self):
        chat = chats.guardar(conversa_exemplo())
        evento = self.eventos["aplicar_nome"]
        resultado = evento.fn(chats.novo_chat(), chat["id"], "  ")
        self.assertIn("Introduzir o novo nome", resultado[evento.outputs[-1]])
        self.assertEqual(chats.abrir(chat["id"]), chat)


class InterfaceIntegracaoTest(unittest.IsolatedAsyncioTestCase):
    async def test_eventos_gradio_e_paginas_http(self):
        with tempfile.TemporaryDirectory() as pasta, patch.object(chats, "PASTA_CHATS", Path(pasta)):
            app = criar_app().queue(default_concurrency_limit=1)
            servidor = gr.mount_gradio_app(
                FastAPI(), app, path="/", theme=criar_tema(), footer_links=["runs"], run_history=True,
            )
            eventos = {f.fn.__name__: f for f in app.fns.values() if f.fn}
            sessao = SessionState(app)
            enviar = eventos["enviar_turno"]
            sessao[enviar.inputs[0]._id] = {**chats.novo_chat(), "titulo": "Ensaio HTTP"}
            resposta = Resposta(estado="social", texto="Olá. Como posso ajudar?")
            with patch("app.app.responder", return_value=resposta):
                retorno = await app.process_api(
                    enviar, [None, "Olá", None, "vlm", False], state=sessao,
                )
                while retorno["is_generating"]:
                    retorno = await app.process_api(enviar, [], state=sessao, iterator=retorno["iterator"])
            chat = sessao[enviar.inputs[0]._id]
            self.assertEqual(chats.abrir(chat["id"]), chat)
            retorno = await app.process_api(eventos["abrir_da_lateral"], [chat["id"]], state=sessao)
            self.assertEqual(len(retorno["data"][1]), 2)
            self.assertEqual(retorno["data"][-2], "vlm")
            transporte = httpx.ASGITransport(app=servidor)
            async with httpx.AsyncClient(transport=transporte, base_url="http://testserver") as cliente:
                pagina = await cliente.get("/")
                config = await cliente.get("/config")
                runs = await cliente.get("/gradio_api/runs")
            self.assertEqual(pagina.status_code, 200)
            self.assertEqual(config.status_code, 200)
            self.assertEqual(runs.status_code, 200)
            self.assertEqual(config.json()["footer_links"], ["runs"])
            self.assertTrue(config.json()["run_history"])
            envio = next(d for d in config.json()["dependencies"] if d["api_name"] == "enviar_turno")
            self.assertEqual(envio["api_visibility"], "public")


if __name__ == "__main__":
    unittest.main()
