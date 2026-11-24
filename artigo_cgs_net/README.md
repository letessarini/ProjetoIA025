# Implementação experimental da CGS-Net para segmentação de inundações

**Projeto:** IA025 — segmentação de áreas inundadas  
**Registro:** 23/11/2026  
**Status:** implementação e experimentos iniciais concluídos; avaliação adicional e análise qualitativa pendentes.

## 1. Artigo de referência e objetivo

**Artigo:** *Context-guided segmentation for histopathologic cancer segmentation*. *Scientific Reports* (2025). DOI: https://doi.org/10.1038/s41598-025-86428-7

O artigo apresenta uma rede de segmentação guiada por contexto, originalmente proposta para imagens histopatológicas. Neste projeto, **tentamos implementar uma adaptação da ideia arquitetural da CGS-Net** para segmentação binária de áreas inundadas em dados geoespaciais multicanais. **Não se trata de reprodução fiel ou validação dos resultados do artigo**: domínio, entradas, preparação dos dados e procedimentos de treinamento foram adaptados. O treinamento separado dos encoders e a inicialização específica de cross-attention descritos no artigo não foram reproduzidos integralmente.

## 2. Arquitetura implementada

- Dois encoders MiT-B1 (ramo de detalhe e ramo de contexto), interação por atenção cruzada e decoder semelhante a U-Net.
- Entradas: dois tensores de 7 canais, ambos com resolução 128 × 128 na entrada da rede.
- Detalhe: recorte de 128 × 128; contexto: janela de 256 × 256 reduzida para 128 × 128.
- Saída: logits com duas classes (0 = fundo; 1 = inundação). Rótulo 2 = ignorado no cálculo da perda e das métricas.
- Aproximadamente 32,7 milhões de parâmetros.

## 3. Dados e pré-processamento

- Rasters por data em `rasters/YYYYMMDD.tif` com 14 bandas.
- Canais de entrada: bandas 3, 4, 5, 6, 7, 8 e 9; referência de inundação: banda 10; máscara de validade: banda 14.
- Particionamento por datas disjuntas em `cgs_net/data/patch_mapping.csv` (treino, validação e teste).
- O dataset cria sub-recortes de 128 × 128 a partir dos patches e ignora posições sem contexto completo.
- Amostras observadas: 3.458 treino, 728 validação e 728 teste.
- Estatísticas de média e desvio-padrão calculadas em dados de treinamento e salvas em `cgs_net/data/raw_train_stats.json`.
- Valores inválidos/ausentes são substituídos pela média do canal antes da normalização; atenção especial à banda 6, com cobertura válida significativamente menor.

## 4. Scripts utilizados

| Finalidade | Caminho original |
|---|---|
| Arquitetura | `cgs_net/models/cgs_net.py` |
| Dataset | `cgs_net/data/dataset.py` |
| Mapeamento de patches | `cgs_net/data/patch_mapping.csv` |
| Cálculo das estatísticas | `cgs_net/data/calculate_stats.py` |
| Estatísticas | `cgs_net/data/raw_train_stats.json` |
| Função de perda | `cgs_net/training/losses.py` |
| **Treinamento** | **`cgs_net/training/train.py`** |
| Avaliação em validação | `cgs_net/evaluation/evaluate.py` |
| Varredura de thresholds na validação | `cgs_net/evaluation/evaluate_thresholds.py` |
| Avaliação no teste | `cgs_net/evaluation/evaluate_test.py` |
| Registro das métricas do teste | `cgs_net/evaluation/save_metrics.py` |

Comando de treinamento (a partir da raiz `~/ProjetoIA025`):

```bash
python -u cgs_net/training/train.py --epochs 10 --batch-size 1 --accumulation 4
```

Sem `--resume`, o treinamento começa do zero e pode sobrescrever `cgs_net/results/`. Com `--resume`, o script retoma o checkpoint disponível. Os checkpoints são `best_model.pth` e `last_model.pth`; o histórico é `training_history.csv`.

Comandos de avaliação:

```bash
# Validação, threshold padrão 0,50
python -u cgs_net/evaluation/evaluate.py

# Comparação de thresholds usando apenas validação
python -u cgs_net/evaluation/evaluate_thresholds.py

# Teste: usado apenas para o baseline com threshold 0,40
python -u cgs_net/evaluation/evaluate_test.py
```

**Nota:** `evaluate_test.py` foi preparado para threshold 0,40; confira o checkpoint apontado pelo script antes de qualquer nova execução. `save_metrics.py` registra valores já obtidos e fixados no código; não executa inferência.

## 5. Experimentos e resultados

### Experimento A — sem normalização

- Focal Loss = 0,95; Dice Loss = 0,05.
- 11 épocas executadas.
- Melhor Dice de validação no threshold 0,50: **0,11453** (época 6).
- Treino Dice na época 11: aproximadamente **0,46185**; validação na época 11: **0,05074**.
- Resultados preservados originalmente em `cgs_net/results_antes_normalizacao/`.

### Experimento B — com normalização (baseline)

- Focal Loss = 0,95; Dice Loss = 0,05; 10 épocas.
- Melhor checkpoint: época 8; Dice de validação no threshold 0,50 = **0,15029**.
- Seleção do threshold na validação: **0,40**; Precision **0,2056**, Recall **0,2864**, Dice **0,2394**.
- Avaliação do conjunto de **teste** com checkpoint da época 8 e threshold 0,40:

| Métrica | Resultado |
|---|---:|
| TP | 70.678 |
| FP | 178.458 |
| FN | 122.467 |
| TN | 9.045.237 |
| Pixels válidos | 9.416.840 |
| Precision | 0,283692 |
| Recall | 0,365932 |
| Dice | **0,319607** |
| IoU | **0,190198** |

- Cópia sugerida dos resultados: `cgs_net/results_baseline_normalizado/`.

### Experimento C — com normalização e novos pesos de perda

- Focal Loss = **0,50**; Dice Loss = **0,50**; gamma = 2,0; ignore_index = 2.
- 10 épocas, batch size 1, acumulação de gradientes 4.
- Época 10: Train Loss **0,2540**, Train Dice **0,5639**; Val Loss **0,4014**, Val Dice **0,2394**.
- Melhor Dice de validação com threshold 0,50: **0,2466**.
- Varredura na validação: melhor threshold **0,40**, Precision **0,2448**, Recall **0,2602**, Dice **0,2523**.
- Melhora em relação ao baseline normalizado no melhor threshold de validação: **+0,0129 Dice** (1,29 ponto percentual).
- **Não há resultado de teste registrado para este experimento.** Não inferir que ele supera o baseline no teste.
- Cópia sugerida: `cgs_net/results_focal50_dice50/`.

## 6. Interpretação e limitações

A adaptação foi treinada e avaliada com sucesso. A normalização e a alteração dos pesos da loss coincidiram com melhorias nas métricas de validação; entretanto, os experimentos não isolam todas as fontes de variação. Ainda há muitos erros de segmentação e diferença entre desempenho de treino e validação. A classe inundação é minoritária, e a banda 6 apresenta muitos valores ausentes. O resultado do teste de 31,96% de Dice pertence **somente ao experimento B**.

A seleção de pesos, checkpoints e thresholds de futuros experimentos deve ocorrer com treino/validação. O conjunto de teste não deve ser utilizado para escolher hiperparâmetros.

## 7. Próximas etapas

1. Inspecionar máscaras reais e preditas no conjunto de validação.
2. Investigar o tratamento dos dados ausentes, principalmente da banda 6.
3. Comparar com nnU-Net usando mesma divisão e mesma definição de métricas.
4. Documentar diferenças exatas entre a implementação e o método do artigo antes de afirmar reprodução.


