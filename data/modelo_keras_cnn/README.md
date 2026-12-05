# Modelo CNN

O modelo necessário é a versão de cinco classes de `resnet50_seed1.keras` (CNN v2), disponível na [pasta partilhada do passo 3.1](../../README.md#31-preparar-os-ficheiros-e-o-ambiente). Colocar o ficheiro recebido em `ficheiros_setup/` e executar a cópia indicada nas [instruções de setup](../../README.md#32-modelo-da-cnn). O destino é:

```text
data/modelo_keras_cnn/resnet50_seed1.keras
```

Se o ficheiro recebido tiver a extensão adicional `.zip`, o comando copia o modelo inteiro com o nome `.keras`. Os pesos instalados ficam fora do Git.

O caminho, a seed de treino e as classes estão em `configs/cnn.yaml`. A inferência é implementada em `src/cnn_resnet.py`, com pré-processamento e ordem de classes descritos no [protocolo](../../PROTOCOLO.md).

A CNN só é carregada quando há fotografia num modo LLM. O avaliador verifica o hash dos pesos e a correspondência com as partições. Os pesos disponíveis correspondem à seed de treino 1. Reiniciar a aplicação após substituir o modelo.
