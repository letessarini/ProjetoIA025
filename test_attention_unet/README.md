# Previsão da Extensão de Inundações Urbanas com Attention U-Net (Projeto IA025)

Pipeline experimental de segmentação semântica aplicado à previsão de manchas de inundação em **Porto Alegre - RS**, utilizando **Attention U-Net**, perda híbrida (**Focal Tversky + BCE**), pré-processamento por canal sem vazamento de dados e pós-processamento físico baseado em **HAND** (`hand_m`).

---

## 1. O Que Foi Implementado

O código principal (`treinar_unet_2.py`) organiza o fluxo experimental em cinco etapas principais:

* **Divisão espaço-temporal auditada (`montar_split` e `auditar_splits`)**
  * Separa datas de eventos em treino (`70%`), validação (`15%`) e teste (`15%`), além de reter regiões espaciais (`25%` em grades de `512 px`).
  * Avalia separadamente cenários conhecidos no espaço (`validacao` e `teste_tempo`) e cenários em regiões inéditas (`teste_espaco` e `teste_ambos`), auditando patches válidos, patches com água e prevalência real de pixels inundados.
* **Pré-processamento por canal sem vazamento (`PreProcessadorCanais`)**
  * Desnormaliza variáveis brutas com base no `manifest.json`, aplica recorte percentil (`1%` a `99%`) e `log1p` em canais assimétricos (`hand_m`, `precip_max_mmh`, `precip_total_mm`), expande `lulc_idx` em *one-hot* e padroniza (`média` e `desvio padrão`) exclusivamente no conjunto de treino, respeitando a máscara de pixels `valido`.
* **Arquitetura `Attention U-Net` e ablação sistemática de canais (`experimentos`)**
  * Emprega portas de atenção (`AttentionGate`) nas *skip connections* para filtrar ativações irrelevantes, com `CANAIS_BASE = 32`, `LOTE = 4`, `LR = 3e-4`, `AdamW`, `CosineAnnealingLR`, *gradient clipping* (`1.0`) e *early stopping* (`paciência = 15`).
  * Executa ablações sobre os grupos de variáveis (`chuva`, `urbano`, `relevo`, `cota`): `A_so_terreno`, `B_so_chuva`, `C_completo` e variações `D_sem_<grupo>`.
* **Perda híbrida e amostragem sensível ao desbalanceamento (`calcular_perda` e `LoteDePatches`)**
  * Combina **Focal Tversky** ($\alpha = 0,30$, $\beta = 0,70$, $\gamma = 1,25$, peso `0,60`) com **BCE mascarada** (peso `0,40`) para lidar com a baixa prevalência de pixels inundados e prioriza patches com água no treino (`FRAC_MOLHADO_NO_LOTE = 0,80`).
* **Calibração conjunta de limiar e filtro físico HAND + diagnósticos (`calibrar_limiar_e_hand`)**
  * Seleciona o melhor checkpoint pela métrica de validação (`iou_val`), calibra limiar de probabilidade e teto de `hand_m` (`None`, `5 m`, `10 m`, `15 m`, `25 m`) na validação, calcula intervalos de confiança via *bootstrap* (`IC 95%`) e gera curvas de treino/validação (`*_curvas.png`), comparativos gerais e painéis de mapas de erro (`TP`, `FP`, `FN`, pixels inválidos).[cite: 52, 53]

---

## 2. Principais Resultados e Curvas de Treinamento

Na curva de aprendizado do experimento `C_completo (attention_unet)` (`C_completo_curvas.png`), a perda de treino cai de forma contínua até a faixa de `~0,38`, enquanto a perda de validação estabiliza em torno de `~0,40–0,41` e o **IoU de validação** sobe progressivamente até atingir seu pico na **época 75** (`~0,35`), sem divergência severa entre treino e validação[cite: 52].

De modo geral, os experimentos com a **Attention U-Net** apontam três padrões consistentes entre os conjuntos avaliados:

| Cenário / Conjunto | O Que Representa | Comportamento Observado na Attention U-Net |
| :--- | :--- | :--- |
| **`validacao` e `teste_tempo`** | Datas novas em regiões já vistas no treino | Desempenho mais consistente e superior aos baselines simples (`0_tudo_seco` e `0_climatologia`), especialmente quando há canais de terreno/relevo |
| **`teste_espaco` e `teste_ambos`** | Regiões geográficas retidas (nunca vistas no treino) | Queda acentuada de IoU em relação ao teste temporal, evidenciando dificuldade de generalização espacial direta |
| **Ablações (`A`, `B`, `C`, `D`)** | Contribuição de chuva, relevo, cota e urbano | Variáveis de relevo/topografia sustentam a localização da inundação; chuva isolada (`B_so_chuva`) não basta para delimitar a mancha |

> **Dica:** Se quiser incluir os números exatos da sua rodada atual no README, basta copiar os valores de `iou`, `f1`, `precisao` e `recall` diretamente do arquivo `resultados_2.csv` (ou `resultados.csv`) para uma tabela dedicada aqui.

---

## 3. O Que Deu Certo

* **Convergência estável e seleção por `iou_val`:** As curvas de perda e IoU de validação (`C_completo_curvas.png`) mostram aprendizado gradual até a época 75, com ganho claro sobre referências simples em datas novas nas áreas conhecidas[cite: 52, 53].
* **Ausência de vazamento no pré-processamento:** O ajuste de percentis e normalização exclusivamente no conjunto de treino, aliado ao mascaramento de pixels inválidos, manteve o pipeline metodologicamente consistente.
* **Identificação do papel do relevo e da chuva:** As ablações de canais mostraram que a chuva isolada tem baixa capacidade de localizar onde a água acumula e que remover variáveis de relevo prejudica o desempenho, enquanto o pós-processamento com `HAND` ajuda a conter falsos positivos fora de áreas baixas/calhas[cite: 53].
* **Rastreabilidade completa dos experimentos:** Cada execução registra métricas, intervalos de confiança, curvas por época e mapas de erro para inspeção visual de acertos, alarmes falsos e omissões[cite: 53].

---

## 4. O Que Não Deu Certo (Limitações e Próximos Passos)

* **Baixa generalização para regiões inéditas (`teste_espaco` e `teste_ambos`):** O modelo tende a associar características locais estáticas das regiões vistas no treino à ocorrência de inundação, caindo bastante quando avaliado em regiões retidas.
  * *Possíveis soluções:* Ampliar a diversidade espacial dos patches de treino, testar regularizações/aumentações mais amplas e avaliar o impacto de variáveis dinâmicas/hidrológicas adicionais.
* **Desbalanceamento extremo de pixels e sensibilidade a limiar/perda:** Como a inundação ocupa apenas uma pequena fração dos pixels válidos, ajustes em `TVERSKY_ALFA` / `TVERSKY_BETA`, `FRAC_MOLHADO_NO_LOTE` e no teto de `HAND` exigem calibração cuidadosa para não trocar falsos negativos por excesso de falsos positivos (ou vice-versa)[cite: 53].
  * *Possíveis soluções:* Comparar sistematicamente combinações de perdas, limiares e tetos de `HAND` em múltiplas sementes e analisar erros por classe de tamanho de mancha.
* **Dependência de rótulos simulados:** Os alvos de treinamento vêm de simulações hidrodinâmicas e não de observações diretas em campo, o que impõe limites físicos e de representação em eventos extremos.

---

## 5. Como Executar

```bash
python treinar_unet_2.py