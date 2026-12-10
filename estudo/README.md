# Estudo do Assistente da Vinha

Executar os comandos a partir da raiz do repositório, após o [setup da aplicação](../README.md#3-instruções-de-setup). A metodologia está descrita no [protocolo](../PROTOCOLO.md).

## Avaliação

### Avaliar respostas de texto

A comparação textual principal inclui `llm_cnn`, `llm_rag_sem_limiar` e `llm_cnn_rag`, com as mesmas perguntas, sem fotografia e com histórico vazio em cada item. As três condições usam o mesmo LLM, prompt de sistema, instruções gerais, esquema JSON e orçamento de `configs/base.yaml` (8192 tokens de contexto e até 1500 por tentativa de geração). O campo `resposta` é uma lista de afirmações, cada uma com `texto` e `passagens`. Sem RAG, as afirmações usam `passagens: [0]`. Uma lista `resposta` vazia indica recusa. As condições diferem na recuperação, nas citações e na recusa. A CNN não intervém. O CSV de referência fica no registo e não entra no prompt. Para um ensaio curto e para a execução de referência, utilizar nomes diferentes em `--execucao`.

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m estudo.avaliar dados
.\.venv\Scripts\python.exe -m estudo.avaliar texto --execucao ensaio --condicoes llm_cnn llm_rag_sem_limiar llm_cnn_rag --limite 1 --repeticoes 1 --temperaturas 0
.\.venv\Scripts\python.exe -m estudo.avaliar texto --execucao texto-validacao --condicoes llm_cnn llm_rag_sem_limiar llm_cnn_rag
.\.venv\Scripts\python.exe -m estudo.metricas anotar --execucao texto-validacao
.\.venv\Scripts\python.exe -m estudo.metricas resumir --execucoes texto-validacao
```

**macOS ou Linux**

```bash
python -m estudo.avaliar dados
python -m estudo.avaliar texto --execucao ensaio --condicoes llm_cnn llm_rag_sem_limiar llm_cnn_rag --limite 1 --repeticoes 1 --temperaturas 0
python -m estudo.avaliar texto --execucao texto-validacao --condicoes llm_cnn llm_rag_sem_limiar llm_cnn_rag
python -m estudo.metricas anotar --execucao texto-validacao
python -m estudo.metricas resumir --execucoes texto-validacao
```

O mesmo comando com o mesmo nome retoma uma execução interrompida compatível. Alterações ao código, parâmetros, dados ou protocolo exigem um nome novo. Os resumos ficam em `estudo/execucoes/<execucao>/metricas/`. Para a exportação do relatório, indicar todas as execuções selecionadas numa única chamada de `resumir`, com um destino novo, por exemplo `--execucoes texto-final visao-final --destino .\estudo\execucoes\exportacao-final`. O ficheiro `exportacao.json` identifica as execuções e as versões dos dados utilizados. As folhas de anotação permanecem em `estudo/paper/fidelidade/<execucao>/`. Depois de concluída a geração, os dois anotadores preenchem as folhas separadamente e registam o consenso. O resumo calcula as métricas humanas a partir dessas folhas. Consultar [PROTOCOLO.md](../PROTOCOLO.md) e [instruções de anotação](paper/fidelidade/README.md).

A condição intermédia `llm_rag_sem_limiar`, incluída também por predefinição, conserva a recuperação e as citações, mas desliga o corte do reranker. A avaliação de recuperação documental integrada utiliza o CSV central:

```powershell
.\.venv\Scripts\python.exe -m estudo.avaliar_recuperacao --split validacao --modo hibrida --reranker --saida estudo/execucoes/recuperacao-validacao.csv
```

### Preparar o FieldVitis e avaliar imagens

Colocar `fieldvitis.zip` e `outro.zip`, disponíveis na [pasta partilhada do passo 3.1](../README.md#31-preparar-os-ficheiros-e-o-ambiente), em `ficheiros_setup/`. A preparação dos dados de avaliação exige ambos os ficheiros. O segundo contém as 160 imagens adicionais. Executar os comandos a partir da raiz do projeto.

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

As cinco pastas das classes ficam diretamente dentro de `estudo/dados/imagens/`, sem uma pasta `fieldvitis/` adicional. Preservar os originais; se outro arquivo tiver uma pasta exterior, copiar as classes para estes destinos. A preparação confere MD5 com o manifesto original, calcula SHA-256 e duplicados exatos de píxeis, verifica as partições e adapta os IDs sem voltar a sortear imagens.

```text
estudo/dados/imagens/Black_rot/
estudo/dados/imagens/Esca/
estudo/dados/imagens/Healthy/
estudo/dados/imagens/Leaf_blight/
estudo/dados/imagens/Outro/
```

Por exemplo, `Healthy_10.jpg` fica em `estudo/dados/imagens/Healthy/Healthy_10.jpg`.

`estudo/dados/splits.json` adapta a **seed de treino 1**, com 715 registos: 454 de treino, 98 de validação, 99 de teste interno e 64 de `holdout`. As 555 imagens FieldVitis mantêm as divisões anteriores. A avaliação `avaliar imagem` inclui `Outro`: 98 imagens de validação (76 folhas), 99 de teste (77) e 64 de holdout (50). As métricas principais usam só as folhas; `Outro` entra na taxa de rejeição. Os manifestos auxiliares recebidos ficam em `estudo/dados/originais/cnn/`. O `splits.json` original está em `data/originais/cnn/`.

Para verificar apenas o carregamento, a arquitetura e as classes, sem fotografias, executar `.\.venv\Scripts\python.exe -m estudo.verificar_cnn --apenas-modelo`. As verificações de inferência e os percursos com fotografia exigem as imagens de validação. O pré-processamento é conferido pelos testes automáticos.

Ensaiar a implementação e comparar CNN/VLM na validação:

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m estudo.verificar_cnn
.\.venv\Scripts\python.exe -m estudo.verificar_cnn --servicos
.\.venv\Scripts\python.exe -m estudo.avaliar imagem --execucao cnn-ensaio --modelos cnn --seeds 1 --split validacao --limite 4
.\.venv\Scripts\python.exe -m estudo.avaliar imagem --execucao visao-validacao --modelos cnn vlm --seeds 1 --split validacao
.\.venv\Scripts\python.exe -m estudo.metricas resumir --execucoes visao-validacao
```

**macOS ou Linux**

```bash
python -m estudo.avaliar imagem --execucao visao-validacao --modelos cnn vlm --seeds 1 --split validacao
python -m estudo.metricas resumir --execucoes visao-validacao
```

A preparação, o verificador e os dois percursos de avaliação com CNN confirmam o SHA-256 da entrega. Na classificação, o avaliador verifica também a correspondência das partições com o treino e os hashes das imagens executadas. A seed `1` identifica o treino CNN e a sua divisão; a seed de geração do VLM continua a ser `42`. As seeds `42/43/44` das repetições de texto não representam novos treinos CNN. Apenas estão disponíveis pesos da seed 1: não é possível reproduzir três modelos. `estudo.preparar_cnn` adapta as divisões originais da CNN, sem gerar novas amostragens.

Após fixar as condições, comparar **classificação** no teste interno de 99 imagens (77 folhas e 22 `Outro`):

```powershell
.\.venv\Scripts\python.exe -m estudo.avaliar imagem --execucao visao-teste-seed1 --modelos cnn vlm --seeds 1 --split teste
```

As 64 imagens finais (50 folhas e 14 `Outro`) ficaram reservadas nesta integração. Só quando o grupo fechar o protocolo, executar uma vez por condição, guardar os resultados e reservá-los para a avaliação final:

```powershell
.\.venv\Scripts\python.exe -m estudo.avaliar imagem --execucao visao-final-holdout --modelos cnn vlm --seeds 1 --split holdout
.\.venv\Scripts\python.exe -m estudo.metricas resumir --execucoes visao-final-holdout
```

`--limite` só é aceite na validação. O teste interno já consta das análises originais da CNN; não substitui as 64 imagens reservadas. O teste interno tem seis casos de black rot; o holdout tem quatro, abaixo dos seis previstos no D1. As métricas de classificação não medem correção ou fidelidade das respostas. A auditoria de hashes não deteta quase duplicados nem demonstra separação por videira/local de recolha.

### Comparar respostas dos quatro modos

O comando `imagem` anterior mede **classificação**, não a qualidade da resposta à pergunta. Para comparar respostas, fornecer a mesma fotografia e a mesma pergunta aos quatro modos:

```powershell
.\.venv\Scripts\python.exe -m estudo.avaliar respostas-imagem --execucao respostas-foto-validacao --foto ".\estudo\dados\imagens\Esca\Esca_0.jpg" --pergunta "Que doença poderá explicar os sinais desta folha de videira?"
```

O ficheiro tem de existir. Cada condição começa sem histórico e guarda o hash da mesma imagem, os prompts e a resposta em `estudo/execucoes/`. Todos os modos partilham o prompt de sistema, as instruções gerais, o esquema JSON e o limite `max_resposta_tokens` descritos na secção [Avaliar respostas de texto](#avaliar-respostas-de-texto), incluindo a reparação. Com fotografia, cada modo VLM analisa-a numa chamada própria com o mesmo procedimento. O gerador usa essa observação e a fotografia. O modo RAG acrescenta as passagens documentais. Nos modos LLM, a CNN fornece a mesma hipótese e probabilidades com e sem RAG, sem fotografia nem descrição de sinais observados ao gerador. A classificação CNN e a observação inicial do VLM mantêm os seus contratos próprios. Para avaliar apenas o par VLM, utilizar `--condicoes vlm vlm_rag`, sem exigir os pesos CNN.

Exportar as folhas e resumir as anotações:

```powershell
.\.venv\Scripts\python.exe -m estudo.metricas anotar --execucao respostas-foto-validacao
# Preencher as duas folhas e o consenso antes do resumo humano.
.\.venv\Scripts\python.exe -m estudo.metricas resumir --execucoes respostas-foto-validacao
```

A tabela `estudo/execucoes/respostas-foto-validacao/metricas/tabelas/respostas_imagem.csv` reúne os resultados por execução. Para medir a acurácia da doença expressa no texto gerado, preencher `pedido_identificacao` e `classe_resposta` nas folhas humanas. O resumo obtém a classe verdadeira pelo hash em `estudo/dados/splits.json`. Sem anotação, mantêm-se latência, proporção de recusas e contagens de cobertura. A acurácia fica vazia. [Instruções de anotação](paper/fidelidade/README.md)

Cada execução corresponde a um par fotografia/pergunta. Para resumir um conjunto, repetir com pares distintos, todos os modos previstos concluídos e as mesmas configurações e índice dentro de cada split. Usar fotografias do manifesto da seed 1 e rever as folhas de cada execução. O resumo conjunto exporta também `tabelas/acuracia_respostas_imagem.csv` com acurácia, acertos, respostas avaliáveis e cobertura por modo e split.

```powershell
.\.venv\Scripts\python.exe -m estudo.metricas resumir --execucoes respostas-foto-validacao respostas-foto-validacao-2 --destino estudo/execucoes/respostas-conjunto
```

### Comparar conversas com fotografia

O CSV `estudo/dados/perguntas/casos_conversa.csv` reúne os cinco casos do piloto, com uma fotografia e duas perguntas por caso. Os caminhos das fotografias são relativos a `estudo/dados/imagens/`. O caso P01 usa uma imagem `Outro` da validação para ensaiar a rejeição. P03 também é da validação; P02, P04 e P05 pertencem ao treino da CNN (seed 1), pelo que a identificação da CNN nesses casos não deve ser interpretada. A seleção `--caso P03` permite ensaiar o percurso com uma folha de videira da validação.

```powershell
.\.venv\Scripts\python.exe -m estudo.avaliar_conversas --execucao conversas-piloto --caso P03
# Preencher as três folhas criadas em estudo/paper/fidelidade/conversas-piloto/.
.\.venv\Scripts\python.exe -m estudo.metricas resumir --execucoes conversas-piloto
```

O primeiro comando corre `llm_cnn_rag` e `vlm_rag` com três repetições a temperatura 0 por predefinição. Cada conversa começa com a fotografia e a primeira pergunta. O seguimento usa o turno anterior da própria conversa. Usar `--temperatura 0.7` com outro nome de execução para ensaiar a amostragem. O mesmo comando retoma os turnos guardados e cria as folhas quando a execução estiver completa.

Preencher `classe_resposta` na identificação, `resposta_correta` no seguimento e `suportada` nas afirmações. O resumo grava `metricas/tabelas/conversas_imagem.csv` com acertos, cobertura, fidelidade, concordância e IC de 95% da diferença entre modos. O bootstrap reamostra fotografias, com as repetições e os dois modos emparelhados. Com uma única fotografia na execução, o intervalo fica vazio.

Para acrescentar casos de validação ou avaliação final, indicar `validacao` ou `holdout` na coluna `conjunto` e selecionar esse conjunto no comando. Fixar os casos do holdout antes da execução final. Os casos de treino no piloto servem apenas para ensaio funcional.

## Dados e referências

- **FieldVitis v2** · 555 fotografias, licença CC BY 4.0. A classe podridão-negra tem 39 imagens e o conjunto não foi recolhido especificamente em vinhas portuguesas. [Dataset e citação](https://doi.org/10.5281/zenodo.17307846)
- **Outro** · 160 imagens de folhas de feijão, flores e animais. A proveniência está em `estudo/dados/originais/cnn/outro_fontes.csv`.
- **Perguntas** · `estudo/dados/perguntas/perguntas.csv` contém 40 perguntas, com referência e página. Q023 foi substituída por uma pergunta sobre as consequências da desfolha precoce, suportada por D15, página 1, mantendo 15 perguntas respondíveis e cinco de recusa em cada split. As referências bibliográficas estão em [paper/referencias.bib](paper/referencias.bib).

Consultar também os registos de integração da [CNN](integracoes/INTEGRACAO_CNN.md) e do [RAG](integracoes/INTEGRACAO_RAG.md).

## Análise dos resultados

O resumo de classificação usa reamostragem por classe verdadeira para os intervalos de confiança, preservando a contagem de cada classe. Na CNN, `resultados.csv` distingue o tempo até à decisão (`latencia_classificacao_s`) do tempo completo por imagem (`latencia_s`), que inclui o mapa Grad-CAM e a sua codificação quando a imagem é aceite. A tabela de classificação apresenta as médias `latencia_classificacao_media_s` e `latencia_media_s`. Execuções anteriores a esta medição só mostram o tempo completo.

Após obter uma execução de classificação, exportar calibração e erros/abstenções ordenados por confiança:

```powershell
.\.venv\Scripts\python.exe -m estudo.analise --execucao visao-validacao
# Opcional, para desenhar a curva de calibração:
.\.venv\Scripts\python.exe -m pip install matplotlib
.\.venv\Scripts\python.exe -m estudo.analise --execucao visao-validacao --figuras
```

Os CSV e a figura ficam em `estudo/execucoes/<execucao>/analise/`. O ECE mantém dez intervalos e só usa previsões aceites com confiança; as abstenções aparecem nos casos de erro. A confiança do VLM é declarada pelo modelo, não uma probabilidade calibrada. Este comando não ajusta o modelo. Não utilizar resultados de teste/holdout para afinação.

## Testes do estudo

Os testes do estudo estão em `tests/`, junto dos da aplicação. Para executar a suite completa, seguir as [verificações funcionais](../README.md#verificações-funcionais).
