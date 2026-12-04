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
├── ficheiros_setup/          Pasta local dos ficheiros recebidos
├── estudo/                   Avaliação, anotações e materiais do relatório
├── tests/                    Testes da aplicação e do estudo
└── requirements.txt
```

## 3. Instruções de setup

A configuração habitual utiliza a coleção Qdrant partilhada e não exige PDF locais nem reconstrução do índice. A preparação documental opcional está na secção 6.

### 3.1. Preparar os ficheiros e o ambiente

Clonar o repositório ou descompactar o projeto e abrir um terminal na pasta raiz. Instalar o [Python 3.14](https://www.python.org/downloads/) e o [Ollama](https://ollama.com/download).

Colocar em `ficheiros_setup/`, na raiz do projeto, os ficheiros necessários disponíveis no **grupo do WhatsApp**. A pasta acompanha o clone e os ficheiros recebidos ficam fora do Git.

| Ficheiro | Utilização |
|---|---|
| `.env` | Ligar a aplicação à coleção Qdrant partilhada. |
| `resnet50_seed1.keras.zip` ou `resnet50_seed1.keras` | Analisar fotografias nos modos com CNN. |
| `fieldvitis.zip` | Fotografias de folhas de videira para a [avaliação de imagens](#34-ficheiros-para-o-estudo). |
| `outro.zip` | Imagens da classe `Outro` para preparar os dados de avaliação. |
| `docs_do_corpus.zip` | [Importação opcional dos PDF](#61-importar-os-pdf). |

**Ambiente Python**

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

**Modelo da CNN**

A cópia do modelo de cinco classes recebe o nome `modelo_keras_cnn/resnet50_seed1.keras`, mesmo quando a origem tem a extensão adicional `.zip`. **O modelo já está no formato Keras. Copiar o ficheiro inteiro, sem o descompactar.**

**Windows PowerShell**

```powershell
$modeloCnn = '.\ficheiros_setup\resnet50_seed1.keras'
if (-not (Test-Path -LiteralPath $modeloCnn -PathType Leaf)) {
    $modeloCnn += '.zip'
}
Copy-Item -LiteralPath $modeloCnn -Destination '.\modelo_keras_cnn\resnet50_seed1.keras' -ErrorAction Stop
```

**macOS ou Linux**

```bash
modelo_cnn=./ficheiros_setup/resnet50_seed1.keras
if [ ! -f "$modelo_cnn" ]; then
    modelo_cnn="${modelo_cnn}.zip"
fi
cp "$modelo_cnn" ./modelo_keras_cnn/resnet50_seed1.keras
```

### 3.2. Ligar à coleção partilhada

A coleção do grupo chama-se **`videira_fitossanidade`** e está num **servidor Qdrant remoto**, acessível pela Internet. Guarda as passagens dos documentos, os vetores usados na pesquisa e os metadados das fontes. Cada pessoa liga a sua aplicação à mesma coleção. O código Python e os modelos executam-se no computador dessa pessoa.

**O acesso a esta coleção dispensa a instalação de um servidor Qdrant, a descarga do índice e a reindexação dos documentos.** A instalação de `requirements.txt` já inclui o cliente Python que comunica com o servidor. O grupo tem de manter o servidor acessível e disponibilizar o endereço e a chave de acesso por um meio privado.

**Passo 1 — Criar o ficheiro de configuração**

Se ainda não existir um `.env` na raiz, copiar o exemplo. Se a coleção partilhada já estiver configurada, avançar para o passo 3.

**Windows PowerShell**

```powershell
if (-not (Test-Path -LiteralPath '.\.env')) {
    Copy-Item -LiteralPath '.\.env.example' -Destination '.\.env'
}
```

**macOS ou Linux**

```bash
if [ ! -e .env ]; then
    cp .env.example .env
fi
```

**Passo 2 — Preencher os dados fornecidos pelo grupo**

Com o ficheiro recebido em `ficheiros_setup/.env`, copiar para o `.env` da raiz apenas `QDRANT_URL`, `QDRANT_API_KEY` e `QDRANT_COLECAO`, quando fornecida.

**Windows PowerShell**

```powershell
$origemQdrant = @(Get-Content -LiteralPath '.\ficheiros_setup\.env' -Encoding UTF8 -ErrorAction Stop)
$configLocal = @(Get-Content -LiteralPath '.\.env' -Encoding UTF8 -ErrorAction Stop)
foreach ($chaveQdrant in 'QDRANT_URL', 'QDRANT_API_KEY', 'QDRANT_COLECAO') {
    $padraoQdrant = "^\s*(?:export\s+)?$chaveQdrant\s*="
    $linhaQdrant = $origemQdrant -cmatch $padraoQdrant | Select-Object -Last 1
    if ($linhaQdrant) {
        $configLocal = @($configLocal -cnotmatch $padraoQdrant) + $linhaQdrant
    } elseif ($chaveQdrant -ne 'QDRANT_COLECAO') {
        throw "Falta $chaveQdrant em ficheiros_setup/.env."
    }
}
[System.IO.File]::WriteAllLines((Resolve-Path -LiteralPath '.\.env').Path, [string[]]$configLocal)
```

**macOS ou Linux**

```bash
config_local=$(awk '
    function chave(linha) {
        sub(/^[[:space:]]*(export[[:space:]]+)?/, "", linha)
        sub(/[[:space:]]*=.*/, "", linha)
        return linha
    }
    FILENAME == ARGV[1] {
        if ($0 ~ /=/ && chave($0) ~ /^(QDRANT_URL|QDRANT_API_KEY|QDRANT_COLECAO)$/)
            recebidas[chave($0)] = $0
        next
    }
    !(chave($0) in recebidas)
    END {
        if (!("QDRANT_URL" in recebidas) || !("QDRANT_API_KEY" in recebidas)) exit 1
        for (nome in recebidas) print recebidas[nome]
    }
' ./ficheiros_setup/.env ./.env) && printf '%s\n' "$config_local" > ./.env
```

A aplicação lê o `.env` da raiz. Para usar o servidor partilhado, deixar `QDRANT_LOCAL_PATH` ausente ou comentado. As variáveis da sessão têm prioridade sobre o ficheiro. Após alterar a configuração, reiniciar a aplicação.

O `.env` contém credenciais e fica fora do Git. O `.env.example` contém valores fictícios.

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

### 3.4. Ficheiros para o estudo

Para preparar as imagens de avaliação, colocar `fieldvitis.zip` (folhas de videira) e `outro.zip` (classe `Outro`) em `ficheiros_setup/`. Ambos estão disponíveis no grupo do WhatsApp. Executar os comandos de extração e verificação a partir da raiz do projeto.

**Windows PowerShell**

```powershell
Expand-Archive -LiteralPath ".\ficheiros_setup\fieldvitis.zip" -DestinationPath ".\estudo\dados\imagens"
Expand-Archive -LiteralPath ".\ficheiros_setup\outro.zip" -DestinationPath ".\estudo\dados\imagens"
.\.venv\Scripts\python.exe -m estudo.preparar_cnn
```

**macOS ou Linux**

```bash
unzip ./ficheiros_setup/fieldvitis.zip -d ./estudo/dados/imagens
unzip ./ficheiros_setup/outro.zip -d ./estudo/dados/imagens
python -m estudo.preparar_cnn
```

Os detalhes da preparação estão no [README do estudo](estudo/README.md#preparar-o-fieldvitis-e-avaliar-imagens).

O ficheiro `docs_do_corpus.zip` é opcional. Para consultar os PDF locais ou construir um índice local, utilizar o [comando de importação](#61-importar-os-pdf).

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

Colocar `docs_do_corpus.zip` em `ficheiros_setup/`. O importador lê diretamente o ZIP, extrai os PDF para `data/docs/` e identifica-os pelo SHA-256. Se o ZIP estiver noutro local, indicar o caminho entre aspas.

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m src.corpus importar ".\ficheiros_setup\docs_do_corpus.zip"
```

**macOS ou Linux**

```bash
python -m src.corpus importar "./ficheiros_setup/docs_do_corpus.zip"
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
