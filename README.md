# P2 · Tema F — Assistente da Vinha

**Aprendizagem Profunda Aplicada · TP2 · Grupo 2**

## 1. Objetivo

A aplicação ajuda a interpretar uma fotografia de uma folha de videira e a esclarecer perguntas sobre viticultura em português. Nos modos com RAG, procura passagens no corpus, explica a informação e liga as afirmações à página e data da fonte. Quando a evidência é insuficiente, indica-o na conversa.

## 2. Estrutura do repositório

```text
DL_P2_TP2-G2/
├── README.md, PROTOCOLO.md, AI_LOG.md
├── app/                      Interface Gradio
├── src/                      Visão, corpus, índice e conversa
├── configs/                  Modelos, modos da aplicação e parâmetros
├── data/
│   ├── corpus.csv            Metadados, licenças, URLs e SHA-256
│   ├── originais/cnn/splits.json  Ordem original das classes da CNN
│   ├── docs/                 Pasta local dos PDF
│   └── chats/                Conversas guardadas localmente
├── modelo_keras_cnn/          Pesos da CNN e instruções de instalação
├── estudo/                   Avaliação, anotações e materiais do relatório
├── tests/                    Testes da aplicação e do estudo
└── requirements.txt
```

## 3. Instruções de setup

A configuração habitual utiliza a coleção Qdrant partilhada e não exige PDF locais nem reconstrução do índice. A preparação documental opcional está na secção 6.

### 3.1. Preparar o ambiente

Clonar o repositório ou descompactar o projeto e abrir um terminal na pasta raiz. Instalar o [Python 3.14](https://www.python.org/downloads/) e o [Ollama](https://ollama.com/download).

Os ficheiros `.env` e `resnet50_seed1.keras` estão no **grupo do WhatsApp** e não acompanham o clone. Utilizar o conteúdo do `.env` para preencher a configuração descrita na secção 3.2.

Colocar o modelo de cinco classes `resnet50_seed1.keras` em `modelo_keras_cnn/`, dentro da pasta clonada do projeto. O caminho final deve ser `Assistente-de-doen-as-da-vinha\modelo_keras_cnn\resnet50_seed1.keras`. O modelo é ignorado pelo Git e tem de ser copiado para cada instalação local.

Se o ficheiro partilhado aparecer como `resnet50_seed1.keras.zip`, **renomear para `resnet50_seed1.keras`, removendo apenas o `.zip` final**. Não descompactar: o ficheiro já é um modelo Keras completo. Após a renomeação, colocar em `modelo_keras_cnn/`. Se já tiver o nome `resnet50_seed1.keras`, copiar diretamente. `configs/cnn.yaml` centraliza o caminho, a seed de treino e a ordem das classes.

**Windows PowerShell**

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Se o launcher `py -3.14` não reconhecer o Python instalado, verificar `python --version`. Se indicar Python 3.14, o ambiente pode ser criado com `python -m venv .venv`.

Os comandos Python para PowerShell usam diretamente o executável do ambiente virtual. Executar os comandos a partir da pasta raiz do projeto.

**Ativação opcional no PowerShell**

Para ativar o ambiente virtual, caso o PowerShell bloqueie o script `Activate.ps1`, executar os dois comandos seguintes na mesma janela.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

O âmbito `Process` limita o bypass à sessão atual. A alteração termina quando a sessão é fechada.

**macOS ou Linux**

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Com o Ollama aberto, descarregar os modelos. Se o serviço estiver parado, executar `ollama serve` noutro terminal e mantê-lo aberto.

```bash
ollama pull qwen3:1.7b-q4_K_M
ollama pull qwen2.5vl:3b-q4_K_M
ollama list
```

### 3.2. Ligar à coleção partilhada

A coleção do grupo chama-se **`videira_fitossanidade`** e está num **servidor Qdrant remoto**, acessível pela Internet. Guarda as passagens dos documentos, os vetores usados na pesquisa e os metadados das fontes. Cada pessoa liga a sua aplicação à mesma coleção. O código Python e os modelos executam-se no computador dessa pessoa.

**O acesso a esta coleção dispensa a instalação de um servidor Qdrant, a descarga do índice e a reindexação dos documentos.** A instalação de `requirements.txt` já inclui o cliente Python que comunica com o servidor. O grupo tem de manter o servidor acessível e disponibilizar o endereço e a chave de acesso por um meio privado.

**Passo 1 — Criar o ficheiro de configuração**

Se ainda não existir um `.env`, copiar o exemplo na raiz do projeto e abrir o ficheiro local:

```powershell
Copy-Item .env.example .env
notepad .env
```

Se já existir um `.env` preenchido, abrir diretamente com `notepad .env`, preservando os valores existentes. O `.env.example` só contém valores fictícios: clonar ou descompactar o repositório não concede automaticamente acesso ao Qdrant do grupo.

**Passo 2 — Preencher os dados fornecidos pelo grupo**

No `.env`, inserir o conteúdo partilhado no **grupo do WhatsApp** e guardar o ficheiro. O exemplo seguinte mostra apenas as variáveis de acesso ao Qdrant, com valores fictícios:

```dotenv
QDRANT_URL=https://exemplo.invalid:6333
QDRANT_API_KEY=chave_ficticia
QDRANT_COLECAO=videira_fitossanidade
```

`QDRANT_URL` é o endereço do servidor, `QDRANT_API_KEY` permite o acesso e `QDRANT_COLECAO` escolhe a coleção dentro desse servidor. Para usar a coleção partilhada, manter `QDRANT_LOCAL_PATH` comentado ou ausente, pois um caminho local preenchido tem prioridade sobre o servidor remoto.

Manter o `.env` apenas no computador local. É ignorado pelo Git; partilha-se o `.env.example` com valores fictícios. A aplicação carrega o `.env` da raiz do projeto. Variáveis já definidas na sessão PowerShell têm prioridade sobre esse ficheiro. Reiniciar a aplicação após alterar a configuração.

**Passo 3 — Confirmar o acesso e experimentar uma pesquisa**

```powershell
.\.venv\Scripts\python.exe -m src.indice info
.\.venv\Scripts\python.exe -m src.indice pesquisar "Por onde pode entrar na videira o fungo associado à eutipiose?"
```

O primeiro comando deve mostrar a coleção, o número de pontos, os documentos e eventuais documentos em falta. O segundo deve devolver passagens com documento e página. Ambos só leem a coleção. Se a ligação falhar, verificar os valores do `.env`, a ligação à Internet e a disponibilidade do servidor. Após confirmar o acesso, iniciar o Gradio conforme a secção 3.3.

Os modos sem RAG funcionam sem credenciais Qdrant. Sem fotografia, a CNN não é chamada. Para utilizar um índice próprio no computador local, seguir a alternativa da secção 6.2.

A pesquisa documental integrada utiliza `BAAI/bge-m3` por SentenceTransformers, vetores densos normalizados com 1024 dimensões, `Qdrant/bm25` em português, fusão RRF de 10 candidatos, `BAAI/bge-reranker-v2-m3` e cinco passagens finais. Estes modelos são descarregados do Hugging Face na primeira consulta e executados localmente. A primeira execução exige Internet e pode demorar e ocupar vários GB.

A coleção deve ter os vetores nomeados `vetor_denso` (1024, Cosine) e `bm25` (IDF), e os payloads documentais da coleção original. `info` verifica o esquema e os payloads e identifica documentos fora da seleção da coluna `indexar` de `data/corpus.csv`. Também mostra documentos em falta. A confirmação dos pesos e revisões usados originalmente depende dos registos de construção da coleção. Consultar [INTEGRACAO_RAG.md](estudo/integracoes/INTEGRACAO_RAG.md).

### 3.3. Abrir a interface

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m app.app
```

**macOS ou Linux**

```bash
python -m app.app
```

Abrir o endereço local indicado no terminal. Introduzir uma pergunta, anexar uma fotografia JPG ou PNG, ou combinar as duas entradas.

| Modo | Quem analisa a fotografia | Quem responde | Consulta ao corpus |
|---|---|---|---|
| LLM + CNN + RAG | CNN | Qwen3 | Sim |
| LLM + CNN | CNN | Qwen3 | Não |
| VLM | Qwen2.5-VL | Qwen2.5-VL | Não |
| VLM + RAG | Qwen2.5-VL | Qwen2.5-VL | Sim |

Os quatro modos aceitam texto. A fotografia é analisada quando o pedido se refere à imagem ou quando é enviada sozinha. Nos outros pedidos, a interface indica que o anexo ficou por analisar e os seguimentos podem usar o contexto do caso atual. A opção **Voltar a usar a última fotografia** está disponível quando a imagem do último turno com fotografia ficou guardada. Ao rever a mesma folha, uma correção do utilizador mantém o assunto da conversa e a hipótese automática aparece em separado. **Mudar de modo mantém o histórico. Para comparar condições, iniciar uma Nova conversa por condição e voltar a selecionar o modo pretendido** (Nova conversa repõe LLM + CNN + RAG). A análise de uma nova fotografia inicia outro caso na mesma conversa. O modelo recebe até seis turnos relevantes do caso atual. Por baixo do seletor de modo aparecem o nome e a variante do modelo de resposta, o modelo de embeddings quando há RAG e o checkpoint da CNN quando aplicável.

As conversas são guardadas automaticamente após cada resposta em `data/chats/`.

Nos modos RAG, as citações junto de cada afirmação apontam para o URL da fonte com a indicação da página (`#page=N`). O painel lateral mostra um cartão por passagem citada, incluindo passagens distintas da mesma página. Cada cartão mostra o título, a entidade, a data, um excerto curto e a origem quando registada em `data/corpus.csv`. A hipótese visual aparece em separado e não confirma um diagnóstico. Nos modos CNN, imagens classificadas como `Outro` ou com baixa confiança são rejeitadas; os detalhes estão no [protocolo](PROTOCOLO.md#9-configuração).

**Verificações funcionais**

Os testes da aplicação e do estudo, bem como os ensaios com serviços reais, podem ser executados com:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.verificar --sem-rag
.\.venv\Scripts\python.exe -m src.verificar --rag
.\.venv\Scripts\python.exe -m src.verificar --indice-local
```

`--sem-rag` usa o Qwen3 real e proíbe qualquer acesso ao Qdrant. `--rag` verifica a recuperação de D02 p. 6, a citação final e a recusa de uma pergunta fictícia sem suporte. `--indice-local` exige os PDF importados e testa uma amostra de D02 numa coleção temporária local. Cada execução cria uma pasta datada em `data/verificacoes/`, com JSON e hashes do código, configuração e protocolo. Estes são ensaios de funcionamento, não resultados científicos.

## 4. Avaliação e análise dos resultados

Os comandos para executar os ensaios, anotar as respostas e analisar os resultados estão no [README do estudo](estudo/README.md). A metodologia está descrita no [protocolo](PROTOCOLO.md).

## 5. Dados e referências

- **Corpus** · `data/corpus.csv` conserva os 19 registos, incluindo as licenças e os URLs. A configuração inclui 14 documentos, contando com os sete condicionais mantidos. D07 fica excluído da indexação. D10–D12 e D14 ficam reservados para avaliar a recusa. Os PDF e as imagens são ficheiros locais; o índice pode ser a coleção partilhada ou uma coleção local nova.
- **Documentação técnica** · [ChatOllama](https://docs.langchain.com/oss/python/integrations/chat/ollama) · [Gradio](https://www.gradio.app/docs/gradio/blocks)

**Apoio técnico experimental.** Confirmar produtos e doses na DGAV ou com um técnico. [Consulta SIFITO](https://www.dgav.pt/medicamentos/conteudo/produtos-fitofarmaceuticos/divulgacao/)

O registo histórico da integração CNN está em [INTEGRACAO_CNN.md](estudo/integracoes/INTEGRACAO_CNN.md). A comparação e verificação anterior do RAG permanece em [INTEGRACAO_RAG.md](estudo/integracoes/INTEGRACAO_RAG.md).

## 6. Preparação documental opcional

Estas operações permitem importar os PDF e construir um índice local. Para utilizar apenas a coleção partilhada, seguir as instruções da secção 3.

### 6.1. Importar os PDF

Colocar `docs do corpus.zip` na raiz do projeto, ao lado de `README.md` e `requirements.txt`. Manter o ficheiro em formato ZIP. O comando de importação extrai os PDF para `data/docs/` e identifica-os pelo SHA-256. Se o ZIP estiver noutro local, indicar o caminho completo entre aspas.

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m src.corpus importar ".\docs do corpus.zip"
```

**macOS ou Linux**

```bash
python -m src.corpus importar "./docs do corpus.zip"
```

Para tentar obter os PDF pelos URLs registados, utilizar `.\.venv\Scripts\python.exe -m src.corpus descarregar` no PowerShell ou `python -m src.corpus descarregar` em macOS ou Linux.

### 6.2. Construir uma coleção local nova

Este passo é necessário apenas para reconstruir ou testar o índice. A construção reutiliza a extração Markdown por página, limpeza, divisão por cabeçalhos e chunks de 1200 carateres com sobreposição de 200 da implementação original. Utiliza os PDF importados em `data/docs/`, confirmados por SHA-256, e exclui D07, D10–D12 e D14. Não há escrita no serviço partilhado neste comando.

```powershell
.\.venv\Scripts\python.exe -m src.ingestao --local .\data\qdrant_local --colecao videira_teste --ocr por
```

O comando recusa reutilizar uma coleção já existente e não apaga dados. Para outra construção, escolher um caminho e uma coleção novos. Guardar a configuração da ingestão junto do índice local. Fechar a aplicação antes de abrir o mesmo armazenamento local noutro processo.

Para consultar essa coleção, acrescentar ao `.env`:

```dotenv
QDRANT_LOCAL_PATH=data/qdrant_local
QDRANT_COLECAO=videira_teste
```

Em seguida, executar `src.indice info` e iniciar a aplicação. Para voltar à coleção do grupo, remover ou comentar `QDRANT_LOCAL_PATH` e repor `QDRANT_COLECAO=videira_fitossanidade`. Reiniciar a aplicação após alterar o `.env`.

### 6.3. OCR e Tesseract no Windows

O procedimento principal é `--ocr por`, com Tesseract em português. Configurar o OCR antes de executar a construção local da secção 6.2. Como alternativas, `--ocr auto` mantém a seleção automática do PyMuPDF4LLM/RapidOCR e `--ocr off` usa só o texto extraível dos PDF. Instalar o Tesseract e `por.traineddata` e verificar os caminhos:

```powershell
$tess = 'C:\Program Files\Tesseract-OCR'
Test-Path "$tess\tesseract.exe"
Test-Path "$tess\tessdata\por.traineddata"
$env:Path = "$tess;$env:Path"
$env:TESSDATA_PREFIX = "$tess\tessdata"
tesseract --list-langs
.\.venv\Scripts\python.exe -m src.ingestao --local .\data\qdrant_por --colecao videira_por --ocr por
```

Se `por.traineddata` estiver em `data/tessdata`, utilizar `$env:TESSDATA_PREFIX = (Resolve-Path '.\data\tessdata').Path`. Repetir a configuração em cada nova janela de PowerShell. O modo `por` falha se o OCR português não estiver disponível, sem mudar silenciosamente de motor. Mudar a extração/OCR cria outras passagens e pode mudar os resultados; registar essa alteração antes de comparar ensaios.
