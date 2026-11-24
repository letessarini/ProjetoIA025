# Benchmark GPU — Segmentação de Inundações (IA025)

## Objetivo

Comparar cinco arquiteturas de segmentação semântica para identificar áreas inundadas em patches de imagens, avaliando o desempenho em validação e em diferentes cenários de generalização temporal e espacial.

## Ambiente e dados

- Projeto: `/home/leticia/ProjetoIA025/ProjetoIA025`
- Ambiente Conda: `ia025`
- GPU utilizada: NVIDIA GeForce RTX 3050 (6 GB de VRAM)
- Dataset: 1.458 patches de 256 × 256 pixels
- Entradas: 10 canais (9 bandas/variáveis e 1 máscara de validade)
- Classes: `0` = fundo; `1` = inundação; `2` = ignorar
- Seed registrada nos resultados: `20261022`

Os conjuntos de avaliação são `validacao`, `teste_tempo`, `teste_espaco` e `teste_ambos`. Os resultados foram calculados com os splits definidos pelo benchmark.

## Modelos avaliados

1. `unet` — U-Net
2. `unetpp` — U-Net++
3. `unet_resnet34` — U-Net com encoder ResNet-34
4. `unetpp_resnet34` — U-Net++ com encoder ResNet-34
5. `nnunet_2d` — nnU-Net 2D

Os quatro modelos U-Net utilizaram a rotina de treinamento do projeto; o nnU-Net utilizou seu próprio planejamento e treinador. O orçamento máximo configurado para o benchmark foi de 80 épocas.

## Histórico de execução e correção

### 1. Teste inicial (smoke test)

O teste reduzido foi executado com:

```bash
python benchmark.py --smoke
```

O smoke test concluiu uma época para os cinco modelos, incluindo o nnU-Net 2D, confirmando que o pipeline conseguia inicializar e executar o treinamento.

### 2. Primeira execução completa

Diretório:

```text
results/gpu_benchmark/20261123_184159_807661_full/
```

Os quatro modelos U-Net foram treinados e tiveram seus metadados salvos. O treinamento do nnU-Net falhou no início devido a um erro `torch.cuda.OutOfMemoryError`.

A inspeção do arquivo `nnUNetPlans.json` mostrou que o planejador havia definido:

```text
batch_size = 44
patch_size = [256, 256]
features = [32, 64, 128, 256, 512, 512, 512]
```

O batch size de 44 excedeu a memória disponível na RTX 3050 de 6 GB.

### 3. Alteração no script `nnunet_adapter.py`

Arquivo alterado:

```text
pipeline/models/nnunet_adapter.py
```

Função: `train_benchmark_fold()`.

**Antes:** a configuração `batch_size = 2` era aplicada somente no modo `smoke`:

```python
trainer = get_trainer_from_args(str(dataset_id), "2d", 0, device=torch.device(device))
trainer.num_epochs = epochs

if smoke:
    os.environ["nnUNet_n_proc_DA"] = "0"
    trainer.configuration_manager.configuration["batch_size"] = 2
    trainer.num_iterations_per_epoch = 2
    trainer.num_val_iterations_per_epoch = 1

trainer.run_training()
```

**Depois:** o limite passou a ser aplicado também no treinamento completo, antes de `trainer.run_training()`:

```python
trainer = get_trainer_from_args(str(dataset_id), "2d", 0, device=torch.device(device))
trainer.num_epochs = epochs

# Limit batch size for GPUs with restricted VRAM.
trainer.configuration_manager.configuration["batch_size"] = 2

if smoke:
    os.environ["nnUNet_n_proc_DA"] = "0"
    trainer.num_iterations_per_epoch = 2
    trainer.num_val_iterations_per_epoch = 1

print(
    f"[nnU-Net] Batch size: "
    f"{trainer.configuration_manager.configuration['batch_size']}",
    flush=True,
)

trainer.run_training()
```

Essa alteração evita o uso do batch size automático de 44 no treinamento completo. **Observação:** o `nnUNetPlans.json` pode continuar registrando o valor originalmente planejado, pois o ajuste é realizado em tempo de execução.

### 4. Segunda execução: somente nnU-Net

Após a correção, o nnU-Net foi executado isoladamente:

```bash
python benchmark.py --models nnunet_2d
```

Diretório:

```text
results/gpu_benchmark/20261123_201635_768031_full/
```

O treinamento foi concluído e foram salvos o checkpoint `checkpoint_best.pth`, o arquivo `run_metadata.json` e o `comparison.csv` dessa execução.

## Localização dos resultados

Todos os caminhos abaixo são relativos à raiz do projeto:

```text
results/gpu_benchmark/
├── 20261123_184159_807661_full/
│   ├── comparison.csv                # Resultados dos quatro modelos U-Net
│   ├── split.json
│   ├── 20261123_184200_169230_unet/
│   │   └── run_metadata.json
│   ├── 20261123_185946_207276_unetpp/
│   │   └── run_metadata.json
│   ├── 20261123_192017_659181_unet_resnet34/
│   │   └── run_metadata.json
│   ├── 20261123_194037_573088_unetpp_resnet34/
│   │   └── run_metadata.json
│   └── 20261123_195853_589915_nnunet_2d/  # Execução interrompida
│
├── 20261123_201635_768031_full/
│   ├── comparison.csv                # Resultados do nnU-Net 2D
│   └── 20261123_201635_819364_nnunet_2d/
│       ├── run_metadata.json
│       └── nnUNet_results/
│           └── Dataset901_FloodBenchmark/
│               └── nnUNetTrainer__nnUNetPlans__2d/
│                   └── fold_0/
│                       └── checkpoint_best.pth
│
└── comparison_all_models.csv         # CSV final consolidado
```

O CSV consolidado contém **20 linhas: cinco modelos × quatro conjuntos de avaliação**. Os checkpoints dos demais modelos ficam em seus respectivos diretórios de execução; consulte o conteúdo das pastas para identificar os nomes exatos.

### Como os CSVs foram consolidados

```python
import pandas as pd
from pathlib import Path

root = Path("results/gpu_benchmark")
first = root / "20261123_184159_807661_full/comparison.csv"
second = root / "20261123_201635_768031_full/comparison.csv"
output = root / "comparison_all_models.csv"

df = pd.concat([pd.read_csv(first), pd.read_csv(second)], ignore_index=True)
df.to_csv(output, index=False)

print(df.groupby("model").size())
```

Resultado conferido: cinco modelos, quatro linhas por modelo, totalizando 20 avaliações.

## Resultados comparativos

Valores de **F1-score (%)**. Cada modelo foi avaliado com o threshold selecionado no respectivo conjunto de validação.

| Modelo | Época registrada | Validação | Teste temporal | Teste espacial | Teste combinado |
|---|---:|---:|---:|---:|---:|
| U-Net | 68 | 65,43 | 67,29 | 1,46 | 2,33 |
| U-Net++ | 52 | 66,95 | 70,02 | 0,40 | 0,48 |
| U-Net ResNet-34 | 58 | 70,66 | **72,62** | 0,36 | 1,00 |
| U-Net++ ResNet-34 | 28 | **71,24** | 67,23 | 0,45 | 1,46 |
| nnU-Net 2D | 80 | 45,29 | 41,09 | **6,62** | **8,76** |

Os valores detalhados de IoU, F1, F2, precisão, recall, acurácia, AP aproximada (`ap_binned`) e contagens TP/FP/FN/TN estão em `comparison_all_models.csv`.

### Interpretação

- **Melhor F1 em validação:** U-Net++ ResNet-34 (71,24%).
- **Melhor F1 no teste temporal:** U-Net ResNet-34 (72,62%).
- **Melhor F1 nos testes espacial e combinado:** nnU-Net 2D (6,62% e 8,76%, respectivamente), apesar do desempenho absoluto baixo.
- **Principal limitação:** queda acentuada de desempenho em regiões não vistas durante o treinamento. Nenhum dos cinco modelos demonstrou generalização espacial satisfatória neste benchmark.

Para selecionar um modelo voltado ao cenário temporal, a **U-Net ResNet-34** é a candidata mais forte pelos resultados observados. Para aplicação em novas regiões geográficas, os resultados indicam necessidade de investigação e melhorias adicionais.

## Comandos úteis

Ativar o ambiente e entrar no projeto:

```bash
conda activate ia025
cd /home/leticia/ProjetoIA025/ProjetoIA025
```

Verificar as opções disponíveis:

```bash
python benchmark.py --help
```

Executar um smoke test:

```bash
python benchmark.py --smoke
```

Executar o benchmark completo **(inicia novos treinamentos)**:

```bash
python benchmark.py
```

Treinar apenas o nnU-Net **(inicia novo treinamento)**:

```bash
python benchmark.py --models nnunet_2d
```

Inspecionar os resultados consolidados:

```bash
cat results/gpu_benchmark/comparison_all_models.csv
```

Verificar os checkpoints disponíveis:

```bash
find results/gpu_benchmark -type f \
  \( -name 'best_model.pt' -o -name 'checkpoint_best.pth' \)
```

> **Importante:** na versão do `benchmark.py` examinada, não existe opção `--eval-only`. Executar os comandos de benchmark novamente pode iniciar treinamento do zero. As avaliações já executadas estão registradas nos CSVs e metadados.

## Estado final

- [x] Smoke test dos cinco modelos
- [x] Treinamento e avaliação dos quatro modelos U-Net
- [x] Diagnóstico do erro de memória do nnU-Net
- [x] Ajuste do batch size para 2 no `nnunet_adapter.py`
- [x] Treinamento e avaliação do nnU-Net 2D
- [x] Consolidação dos resultados em `comparison_all_models.csv`
- [ ] Investigar a queda de desempenho na generalização espacial

**Data das execuções documentadas:** 23/11/2026.
