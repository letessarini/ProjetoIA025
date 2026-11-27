"""
================================================================================
TREINAR A U-NET (Versão Adaptada: Attention U-Net + Opção ResNet-34 + Gráficos)
================================================================================
Mantém o pré-processamento por canal, máscara válida, auditoria de splits,
filtro físico HAND e painéis de máscaras, adicionando:
  - Opção de arquitetura: "attention_unet" | "unet_pequena" | "smp_unet_r34"
  - Opção de perda: "hibrida" (Focal Tversky + BCE) | "bce_dice"
  - Seleção de melhor checkpoint por IoU de validação (ou perda de validação)
  - Gráficos de curvas por época (<exp>_curvas.png) e comparativo geral
================================================================================
"""

import os
import csv
import json
import glob
import time
import numpy as np

MODO = "completo"          # "teste" | "baselines" | "completo"

RAIZ = os.path.dirname(os.path.abspath(__file__))
DADOS = os.path.join(RAIZ, "DATASET_UNET", "DATASET_UNET", "DATASET_UNET", "DATASET_UNET")
DESTINO = os.path.join(RAIZ, "resultados_exp7_attention")
os.makedirs(DESTINO, exist_ok=True)

SEMENTE = 20261022

# --- split ---
FRAC_DATAS = (0.70, 0.15, 0.15)     # treino, validacao, teste
LADO_REGIAO_PX = 512                # 512 px de 20 m = 10,2 km
FRAC_REGIOES_RETIDAS = 0.25
MIN_FRAC_VALIDA_TREINO = 0.05

# --- treino e arquitetura ---
ARQUITETURA = "attention_unet"      # "attention_unet" | "unet_pequena" | "smp_unet_r34"
USAR_PESOS_IMAGENET = False         # True tenta baixar/usar pesos ImageNet no smp_unet_r34
TIPO_PERDA = "hibrida"              # "hibrida" | "bce_dice"
SALVAR_POR = "iou_val"              # "iou_val" | "perda_val"
CANAIS_BASE = 32
EPOCAS = 80
PACIENCIA = 15
LOTE = 4
LR = 3e-4
WEIGHT_DECAY = 1e-5
# --- Ajustes focados em desbalanceamento de pixels ---
FRAC_MOLHADO_NO_LOTE = 0.80          # mais patches com água por lote no treino
TVERSKY_ALFA, TVERSKY_BETA = 0.30, 0.70  # equilíbrio entre FP (alfa) e FN (beta) ajusta o treino para dizer à rede se ela deve evitar deixar escapar inundação (beta maior) ou evitar alarme falso (alfa maior).
FOCAL_GAMMA = 1.25                   # foco moderado em exemplos difíceis
PESO_BCE = 0.40                      # 60% Focal Tversky + 40% BCE mascarada

# --- pré-processamento por canal ---
USAR_ONEHOT_LULC = True
CANAIS_LOG1P = ("hand_m", "precip_max_mmh", "precip_total_mm")
CANAIS_CLIP_PCT = ("hand_m", "precip_max_mmh", "precip_total_mm", "log_area_contrib")
CLIP_PERCENTIS = (1.0, 99.0)
MASCARAR_ENTRADA_VALIDO = True
AUGMENTACAO_GEOMETRICA = True
N_AMOSTRAS_MASCARA = 4

# --- pós-processamento físico com HAND ---
USAR_FILTRO_HAND = True
TETOS_HAND_M = (None, 5.0, 10.0, 15.0, 25.0)

# --- avaliacao ---
LIMIARES = tuple(np.round(np.arange(0.02, 0.90, 0.01), 3))
N_BOOTSTRAP = 300

GRUPOS = {
    "chuva": ("precip_total_mm", "precip_max_mmh"),
    "urbano": ("lulc_idx", "imperv", "susc_via"),
    "relevo": ("decl_pct", "hand_m", "log_area_contrib", "cota_m"),
    "cota": ("cota_m",),
}

PROPORCOES_SECOS = [0.0, 0.25, 0.50, 0.75, 1.0]


# =============================================================================
# 1. SPLIT, AUDITORIA E BALANCEAMENTO
# =============================================================================

def regiao_do_patch(y0, x0, lado=LADO_REGIAO_PX):
    return (int(y0) // int(lado), int(x0) // int(lado))


def dividir_datas(datas, chuva, frac=FRAC_DATAS, semente=SEMENTE):
    ordem = sorted(range(len(datas)), key=lambda i: (-float(chuva[i]), str(datas[i])))
    n = len(ordem)
    alvo = [int(round(f * n)) for f in frac]
    alvo[0] = n - alvo[1] - alvo[2]
    rng = np.random.RandomState(semente)
    sequencia = (["treino"] * alvo[0] + ["val"] * alvo[1] + ["teste"] * alvo[2])
    rng.shuffle(sequencia)
    return {str(datas[i]): sequencia[pos] for pos, i in enumerate(ordem)}


def dividir_regioes(regioes, frac_retida=FRAC_REGIOES_RETIDAS, semente=SEMENTE):
    regs = sorted(set(regioes))
    rng = np.random.RandomState(semente + 1)
    n_ret = max(1, int(round(frac_retida * len(regs))))
    idx = rng.permutation(len(regs))[:n_ret]
    retidas = {regs[i] for i in idx}
    return {r: ("retida" if r in retidas else "treino") for r in regs}


def conjunto_do_patch(papel_data, papel_regiao):
    if papel_regiao == "treino":
        if papel_data == "treino":
            return "treino"
        if papel_data == "val":
            return "validacao"
        return "teste_tempo"
    if papel_data == "treino":
        return "teste_espaco"
    if papel_data == "teste":
        return "teste_ambos"
    return None


def montar_split(itens, lado=LADO_REGIAO_PX, frac=FRAC_DATAS,
                 frac_reg=FRAC_REGIOES_RETIDAS, semente=SEMENTE):
    vistos = {}
    for _, d, _, _, mm in itens:
        if d not in vistos:
            vistos[d] = float(mm)
    datas = sorted(vistos)
    chuva = [vistos[d] for d in datas]
    papel_d = dividir_datas(datas, chuva, frac, semente)
    regs = [regiao_do_patch(y0, x0, lado) for _, _, y0, x0, _ in itens]
    papel_r = dividir_regioes(regs, frac_reg, semente)

    saida = {}
    for (cam, d, y0, x0, _), r in zip(itens, regs):
        c = conjunto_do_patch(papel_d[d], papel_r[r])
        if c is not None:
            saida.setdefault(c, []).append(cam)
    return saida, papel_d, papel_r


def auditar_splits(saida):
    print("\nAuditoria de patches válidos e positivos por conjunto:")
    for conj, arqs in saida.items():
        n_total = len(arqs)
        n_molhados = 0
        n_sem_valido = 0
        px_pos = 0
        px_val = 0
        for cam in arqs:
            with np.load(cam, allow_pickle=False) as d:
                y = np.asarray(d["y"])
                v = np.asarray(d["valido"]) if "valido" in d else np.ones_like(y)
            m = v == 1
            v_cnt = int(m.sum())
            p_cnt = int(((y == 1) & m).sum())
            px_val += v_cnt
            px_pos += p_cnt
            if v_cnt == 0:
                n_sem_valido += 1
            if p_cnt > 0:
                n_molhados += 1
        prev = 100.0 * px_pos / max(1, px_val)
        print(f"  %-14s patches=%4d | com_agua=%4d | sem_valido=%3d | prevalencia_real=%.2f%%"
              % (conj, n_total, n_molhados, n_sem_valido, prev))


def filtrar_treino_por_balanceamento(arquivos_treino, frac_secos, semente=SEMENTE):
    molhados, secos = [], []
    for cam in arquivos_treino:
        with np.load(cam, allow_pickle=False) as d:
            y = np.asarray(d["y"])
            v = np.asarray(d["valido"]) if "valido" in d else np.ones_like(y)
            if int(((y == 1) & (v == 1)).sum()) > 0:
                molhados.append(cam)
            else:
                secos.append(cam)

    if frac_secos >= 1.0:
        return molhados + secos
    if frac_secos <= 0.0:
        return molhados

    rng = np.random.RandomState(semente)
    n_secos_alvo = int(round(len(secos) * frac_secos))
    secos_escolhidos = list(rng.choice(secos, size=n_secos_alvo, replace=False)) if n_secos_alvo > 0 else []
    return molhados + secos_escolhidos


# =============================================================================
# 1B. PRÉ-PROCESSAMENTO POR CANAL (SEM VAZAMENTO)
# =============================================================================

class PreProcessadorCanais(object):
    def __init__(self, canais_brutos, manifest, usar_onehot_lulc=USAR_ONEHOT_LULC,
                 canais_log1p=CANAIS_LOG1P, canais_clip_pct=CANAIS_CLIP_PCT,
                 clip_percentis=CLIP_PERCENTIS, mascarar_entrada=MASCARAR_ENTRADA_VALIDO):
        self.canais_brutos = list(canais_brutos)
        self.idx_bruto = {c: i for i, c in enumerate(self.canais_brutos)}
        self.norm_min_max = manifest.get("normalizacao", {})
        self.usar_onehot_lulc = bool(usar_onehot_lulc and "lulc_idx" in self.idx_bruto)
        self.canais_log1p = set(canais_log1p)
        self.canais_clip_pct = set(canais_clip_pct)
        self.clip_percentis = clip_percentis
        self.mascarar_entrada = bool(mascarar_entrada)

        classes_man = manifest.get("classes_lulc", [])
        self.classes_lulc = [int(c) for c in classes_man] if classes_man else list(range(13))
        self.clip_limites = {}
        self.stats_treino = {}
        self.ajustado = False

    def _desnormalizar_bruto(self, nome, arr):
        x = np.asarray(arr, dtype="float32")
        if nome in self.norm_min_max:
            lo, hi = self.norm_min_max[nome]
            lo, hi = float(lo), float(hi)
            if hi > lo:
                x = lo + x * (hi - lo)
        return x

    def _transformar_base(self, X_bruto, valido=None):
        out = {}
        m_bool = (np.asarray(valido) > 0.5) if valido is not None else None
        for nome, idx in self.idx_bruto.items():
            arr = self._desnormalizar_bruto(nome, X_bruto[idx])
            if nome == "lulc_idx" and self.usar_onehot_lulc:
                codigos = np.rint(arr).astype("int64")
                for cls_val in self.classes_lulc:
                    mapa_cls = (codigos == cls_val).astype("float32")
                    if self.mascarar_entrada and m_bool is not None:
                        mapa_cls = np.where(m_bool, mapa_cls, 0.0)
                    out[f"lulc_cls_{cls_val}"] = mapa_cls
            else:
                if nome in self.clip_limites:
                    p_lo, p_hi = self.clip_limites[nome]
                    arr = np.clip(arr, p_lo, p_hi)
                if nome in self.canais_log1p:
                    arr = np.log1p(np.clip(arr, 0.0, None))
                if self.mascarar_entrada and m_bool is not None and nome != "mascara_valida":
                    arr = np.where(m_bool, arr, 0.0)
                out[nome] = arr.astype("float32")
        return out

    def nomes_canais_expandidos(self):
        nomes = []
        for nome in self.canais_brutos:
            if nome == "lulc_idx" and self.usar_onehot_lulc:
                for cls_val in self.classes_lulc:
                    nomes.append(f"lulc_cls_{cls_val}")
            else:
                nomes.append(nome)
        return nomes

    def ajustar_no_treino(self, arquivos_treino, max_patches=None, semente=SEMENTE):
        arqs = list(arquivos_treino)
        if max_patches is not None and len(arqs) > max_patches:
            rng = np.random.RandomState(semente)
            arqs = list(rng.choice(arqs, size=max_patches, replace=False))

        amostras_pct = {c: [] for c in self.canais_clip_pct if c in self.idx_bruto}
        for cam in arqs:
            with np.load(cam, allow_pickle=False) as d:
                X_b = np.asarray(d["X"], dtype="float32")
                v = np.asarray(d["valido"], dtype="bool") if "valido" in d else np.ones(X_b.shape[1:], dtype=bool)
            for c in list(amostras_pct.keys()):
                arr_c = self._desnormalizar_bruto(c, X_b[self.idx_bruto[c]])
                vals = arr_c[v] if v.any() else arr_c.ravel()
                if vals.size > 0:
                    if vals.size > 4096:
                        vals = vals[::max(1, vals.size // 4096)]
                    amostras_pct[c].append(vals.astype("float64"))

        p_low_q, p_high_q = self.clip_percentis
        for c, listas in amostras_pct.items():
            if listas:
                cat = np.concatenate(listas)
                self.clip_limites[c] = (float(np.percentile(cat, p_low_q)), float(np.percentile(cat, p_high_q)))

        nomes = self.nomes_canais_expandidos()
        soma = {n: 0.0 for n in nomes}
        soma_sq = {n: 0.0 for n in nomes}
        cont = {n: 0 for n in nomes}

        for cam in arqs:
            with np.load(cam, allow_pickle=False) as d:
                X_b = np.asarray(d["X"], dtype="float32")
                v = np.asarray(d["valido"], dtype="bool") if "valido" in d else np.ones(X_b.shape[1:], dtype=bool)
            mapa = self._transformar_base(X_b, valido=v)
            for n in nomes:
                if n.startswith("lulc_cls_") or n == "mascara_valida":
                    continue
                vals = mapa[n][v] if v.any() else mapa[n].ravel()
                if vals.size > 0:
                    vals64 = vals.astype("float64")
                    soma[n] += float(vals64.sum())
                    soma_sq[n] += float((vals64 ** 2).sum())
                    cont[n] += int(vals64.size)

        for n in nomes:
            if n.startswith("lulc_cls_") or n == "mascara_valida":
                self.stats_treino[n] = (0.0, 1.0)
            elif cont[n] > 0:
                media = soma[n] / cont[n]
                var = max(0.0, (soma_sq[n] / cont[n]) - (media ** 2))
                std = float(np.sqrt(var))
                self.stats_treino[n] = (float(media), std if std > 1e-6 else 1.0)
            else:
                self.stats_treino[n] = (0.0, 1.0)

        self.ajustado = True
        return self

    def aplicar(self, X_bruto, indices_expandidos, valido=None):
        mapa = self._transformar_base(X_bruto, valido=valido)
        nomes = self.nomes_canais_expandidos()
        m_bool = (np.asarray(valido) > 0.5) if valido is not None else None
        pilha = []
        for idx in indices_expandidos:
            nome = nomes[idx]
            arr = mapa[nome]
            if not (nome.startswith("lulc_cls_") or nome == "mascara_valida") and self.ajustado:
                media, std = self.stats_treino.get(nome, (0.0, 1.0))
                arr = np.clip((arr - media) / std, -8.0, 8.0)
                if self.mascarar_entrada and m_bool is not None:
                    arr = np.where(m_bool, arr, 0.0)
            pilha.append(arr.astype("float32"))
        return np.stack(pilha, axis=0)

    def extrair_hand_bruto(self, X_bruto):
        if "hand_m" not in self.idx_bruto:
            return None
        return self._desnormalizar_bruto("hand_m", X_bruto[self.idx_bruto["hand_m"]])


def indices_dos_canais_expandidos(nomes_expandidos, usar_brutos, usar_onehot_lulc=USAR_ONEHOT_LULC):
    indices = []
    for u in usar_brutos:
        if u == "lulc_idx" and usar_onehot_lulc:
            correspondentes = [i for i, n in enumerate(nomes_expandidos) if n.startswith("lulc_cls_")]
            if not correspondentes:
                raise ValueError("Canais One-Hot de lulc_idx não encontrados.")
            indices.extend(correspondentes)
        else:
            if u not in nomes_expandidos:
                raise ValueError(f"Canal inexistente após expansão: {u}")
            indices.append(nomes_expandidos.index(u))
    return indices


# =============================================================================
# 2. MÉTRICAS, LIMIAR E FILTRO HAND
# =============================================================================

def contar(pred, alvo, valido=None):
    p = np.asarray(pred).astype(bool).ravel()
    a = np.asarray(alvo).astype(bool).ravel()
    m = np.ones_like(p, dtype=bool) if valido is None else np.asarray(valido).astype(bool).ravel()
    p, a = p[m], a[m]
    return (int(np.sum(p & a)), int(np.sum(p & ~a)),
            int(np.sum(~p & a)), int(np.sum(~p & ~a)))


def metricas(tp, fp, fn, tn, eps=1e-9):
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    n = tp + fp + fn + tn
    return {"iou": tp / (tp + fp + fn + eps),
            "f1": 2 * prec * rec / (prec + rec + eps),
            "precisao": prec, "recall": rec,
            "acuracia": (tp + tn) / (n + eps),
            "prevalencia": (tp + fn) / (n + eps),
            "frac_prevista": (tp + fp) / (n + eps),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def ic_iou(probs, alvos, validos, limiar, n=N_BOOTSTRAP, semente=SEMENTE):
    cs = [contar(np.asarray(p) >= limiar, a, v) for p, a, v in zip(probs, alvos, validos)]
    if not cs:
        return (float("nan"), float("nan"))
    arr = np.array(cs, dtype="float64")
    rng = np.random.RandomState(semente)
    vals = []
    for _ in range(n):
        i = rng.randint(0, len(arr), len(arr))
        tp, fp, fn, _tn = arr[i].sum(axis=0)
        vals.append(tp / (tp + fp + fn + 1e-9))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def melhor_limiar(probs, alvos, validos, limiares=LIMIARES, criterio="iou"):
    melhor, valor = limiares[0], -1.0
    for t in limiares:
        tp = fp = fn = tn = 0
        for p, a, v in zip(probs, alvos, validos):
            c = contar(np.asarray(p) >= t, a, v)
            tp += c[0]; fp += c[1]; fn += c[2]; tn += c[3]
        m = metricas(tp, fp, fn, tn)[criterio]
        if m > valor:
            melhor, valor = float(t), float(m)
    return melhor, valor


def aplicar_filtro_hand(probs, hands, teto_hand):
    if teto_hand is None or hands is None:
        return [np.asarray(p, dtype="float32") for p in probs]
    out = []
    for p, h in zip(probs, hands):
        arr_p = np.asarray(p, dtype="float32")
        if h is None:
            out.append(arr_p)
        else:
            arr_h = np.asarray(h, dtype="float32")
            out.append(np.where(arr_h <= float(teto_hand), arr_p, 0.0).astype("float32"))
    return out


def calibrar_limiar_e_hand(probs_val, alvos_val, validos_val, hands_val=None,
                             tetos_hand=TETOS_HAND_M, usar_filtro=USAR_FILTRO_HAND):
    if not usar_filtro or hands_val is None or any(h is None for h in hands_val):
        t, val = melhor_limiar(probs_val, alvos_val, validos_val)
        return t, None, val

    melhor_t, melhor_h, melhor_val = LIMIARES[0], None, -1.0
    for h_lim in tetos_hand:
        p_filt = aplicar_filtro_hand(probs_val, hands_val, h_lim)
        t, val = melhor_limiar(p_filt, alvos_val, validos_val)
        if val > melhor_val:
            melhor_t, melhor_h, melhor_val = t, h_lim, val
    return melhor_t, melhor_h, melhor_val


# =============================================================================
# 3. BASELINES E ABLAÇÃO DE CANAIS
# =============================================================================

def posicao_do_nome(caminho):
    b = os.path.basename(caminho)
    if b.endswith(".npz"):
        b = b[:-4]
    partes = b.split("_")
    return int(partes[-2][1:]), int(partes[-1][1:])


def climatologia_na_grade(arquivos, forma, lado):
    soma = np.zeros(forma, dtype="float64")
    cont = np.zeros(forma, dtype="float64")
    for cam in arquivos:
        y0, x0 = posicao_do_nome(cam)
        with np.load(cam, allow_pickle=False) as d:
            y = np.asarray(d["y"], dtype="float64")
            v = np.asarray(d["valido"], dtype="float64") if "valido" in d else np.ones_like(y)
        h, w = y.shape
        y1, x1 = min(y0 + h, forma[0]), min(x0 + w, forma[1])
        soma[y0:y1, x0:x1] += (y * v)[:y1 - y0, :x1 - x0]
        cont[y0:y1, x0:x1] += v[:y1 - y0, :x1 - x0]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cont > 0, soma / np.maximum(cont, 1e-9), 0.0)


def recortar(grade_freq, y0, x0, lado):
    out = np.zeros((lado, lado), dtype="float64")
    h = min(lado, grade_freq.shape[0] - y0)
    w = min(lado, grade_freq.shape[1] - x0)
    if h > 0 and w > 0:
        out[:h, :w] = grade_freq[y0:y0 + h, x0:x0 + w]
    return out


def prever_climatologia(freq_grade, arquivos, lado):
    return [recortar(freq_grade, *posicao_do_nome(c), lado=lado) for c in arquivos]


def prever_constante(forma, valor, n):
    return [np.full(forma, float(valor))] * n


def canal_como_probabilidade(Xs, i):
    return [np.asarray(X[i], dtype="float64") for X in Xs]


def experimentos(canais, grupos=GRUPOS):
    todos = tuple(canais)
    chuva = tuple(c for c in grupos["chuva"] if c in canais)
    terreno = tuple(c for c in todos if c not in chuva)
    exps = []
    if chuva:
        exps.append(("A_so_terreno", terreno))
        exps.append(("B_so_chuva", chuva))
    exps.append(("C_completo", todos))
    for nome, membros in sorted(grupos.items()):
        presentes = tuple(c for c in membros if c in canais)
        if not presentes:
            continue
        resto = tuple(c for c in todos if c not in presentes)
        if resto and resto != todos:
            exps.append(("D_sem_%s" % nome, resto))
    vistos, saida = set(), []
    for nome, cs in exps:
        if cs and cs not in vistos:
            vistos.add(cs)
            saida.append((nome, cs))
    return saida


# =============================================================================
# 4. REDES, PERDAS E TREINO
# =============================================================================

def construir_rede(n_canais, arquitetura=ARQUITETURA, usar_imagenet=USAR_PESOS_IMAGENET):
    import torch
    import torch.nn as nn

    def bloco(a, b):
        return nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),
            nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b),
            nn.ReLU(inplace=True))

    class AttentionGate(nn.Module):
        def __init__(self, F_g, F_l, F_int):
            super(AttentionGate, self).__init__()
            self.W_g = nn.Sequential(
                nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
                nn.BatchNorm2d(F_int)
            )
            self.W_x = nn.Sequential(
                nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
                nn.BatchNorm2d(F_int)
            )
            self.psi = nn.Sequential(
                nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
                nn.BatchNorm2d(1),
                nn.Sigmoid()
            )
            self.relu = nn.ReLU(inplace=True)

        def forward(self, g, x):
            psi = self.relu(self.W_g(g) + self.W_x(x))
            return x * self.psi(psi)

    class AttentionUNet(nn.Module):
        def __init__(self, cin, base=CANAIS_BASE):
            super(AttentionUNet, self).__init__()
            c = [base, base * 2, base * 4, base * 8]
            self.e1, self.e2 = bloco(cin, c[0]), bloco(c[0], c[1])
            self.e3, self.e4 = bloco(c[1], c[2]), bloco(c[2], c[3])
            self.pool = nn.MaxPool2d(2)
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

            self.att3 = AttentionGate(F_g=c[3], F_l=c[2], F_int=c[2] // 2)
            self.att2 = AttentionGate(F_g=c[2], F_l=c[1], F_int=c[1] // 2)
            self.att1 = AttentionGate(F_g=c[1], F_l=c[0], F_int=c[0] // 2)

            self.d3 = bloco(c[3] + c[2], c[2])
            self.d2 = bloco(c[2] + c[1], c[1])
            self.d1 = bloco(c[1] + c[0], c[0])
            self.saida = nn.Conv2d(c[0], 1, 1)

        def forward(self, x):
            s1 = self.e1(x)
            s2 = self.e2(self.pool(s1))
            s3 = self.e3(self.pool(s2))
            b = self.e4(self.pool(s3))

            up3 = self.up(b)
            x = self.d3(torch.cat([up3, self.att3(g=up3, x=s3)], 1))

            up2 = self.up(x)
            x = self.d2(torch.cat([up2, self.att2(g=up2, x=s2)], 1))

            up1 = self.up(x)
            x = self.d1(torch.cat([up1, self.att1(g=up1, x=s1)], 1))
            return self.saida(x)

    class UNetPequena(nn.Module):
        def __init__(self, cin, base=CANAIS_BASE):
            super(UNetPequena, self).__init__()
            c = [base, base * 2, base * 4, base * 8]
            self.e1, self.e2 = bloco(cin, c[0]), bloco(c[0], c[1])
            self.e3, self.e4 = bloco(c[1], c[2]), bloco(c[2], c[3])
            self.pool = nn.MaxPool2d(2)
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.d3 = bloco(c[3] + c[2], c[2])
            self.d2 = bloco(c[2] + c[1], c[1])
            self.d1 = bloco(c[1] + c[0], c[0])
            self.saida = nn.Conv2d(c[0], 1, 1)

        def forward(self, x):
            s1 = self.e1(x)
            s2 = self.e2(self.pool(s1))
            s3 = self.e3(self.pool(s2))
            b = self.e4(self.pool(s3))
            x = self.d3(torch.cat([self.up(b), s3], 1))
            x = self.d2(torch.cat([self.up(x), s2], 1))
            x = self.d1(torch.cat([self.up(x), s1], 1))
            return self.saida(x)

    if arquitetura == "smp_unet_r34":
        try:
            import segmentation_models_pytorch as smp
            pesos = "imagenet" if usar_imagenet else None
            return smp.Unet(encoder_name="resnet34", encoder_weights=pesos,
                            in_channels=n_canais, classes=1)
        except Exception as e:
            print(f"  AVISO: não foi possível carregar smp_unet_r34 ({e}). Usando AttentionUNet.")
            return AttentionUNet(n_canais)

    if arquitetura == "unet_pequena":
        return UNetPequena(n_canais)
    return AttentionUNet(n_canais)


def calcular_perda(logits, alvo, valido, tipo_perda=TIPO_PERDA,
                   alfa=TVERSKY_ALFA, beta=TVERSKY_BETA,
                   gamma=FOCAL_GAMMA, peso_bce=PESO_BCE, eps=1e-6):
    import torch
    import torch.nn.functional as F

    m = (valido > 0.5).float()
    bce_map = F.binary_cross_entropy_with_logits(logits, alvo, reduction="none") * m
    bce = bce_map.sum() / m.sum().clamp(min=1.0)

    p = torch.sigmoid(logits) * m
    a = alvo * m
    tp = (p * a).sum(dim=(1, 2, 3))
    fp = (p * (1.0 - a)).sum(dim=(1, 2, 3))
    fn = ((1.0 - p) * a).sum(dim=(1, 2, 3))

    if tipo_perda == "bce_dice":
        dice_loss = (1.0 - (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)).mean()
        return bce + dice_loss

    ti = (tp + eps) / (tp + alfa * fp + beta * fn + eps)
    focal_tversky = ((1.0 - ti).clamp(min=0.0, max=1.0) ** gamma).mean()
    return (1.0 - peso_bce) * focal_tversky + peso_bce * bce


def iou_rapida_lote(logits, alvo, valido, limiar=0.3):
    import torch
    m = (valido > 0.5)
    p = (torch.sigmoid(logits) >= limiar) & m
    a = (alvo > 0.5) & m
    tp = float((p & a).sum().item())
    fp = float((p & (~a)).sum().item())
    fn = float(((~p) & a).sum().item())
    return tp / max(1.0, tp + fp + fn)


class LoteDePatches(object):
    def __init__(self, arquivos, idx_canais, treino, preprocessador=None, semente=SEMENTE,
                 min_frac_valida=MIN_FRAC_VALIDA_TREINO):
        self.idx = list(idx_canais)
        self.treino = treino
        self.prep = preprocessador
        self.rng = np.random.RandomState(semente)
        self.arquivos = []
        self.molhados, self.secos = [], []

        for a in arquivos:
            with np.load(a, allow_pickle=False) as d:
                y = np.asarray(d["y"])
                v = np.asarray(d["valido"]) if "valido" in d else np.ones_like(y)
                m = v == 1
                if treino and min_frac_valida > 0.0 and float(m.mean()) < min_frac_valida:
                    continue
                self.arquivos.append(a)
                if int(((y == 1) & m).sum()) > 0:
                    self.molhados.append(a)
                else:
                    self.secos.append(a)

        if not self.arquivos:
            self.arquivos = list(arquivos)

    def __len__(self):
        return len(self.arquivos)

    def ler(self, caminho, retornar_hand=False):
        with np.load(caminho, allow_pickle=False) as d:
            X_b = np.asarray(d["X"], dtype="float32")
            y = np.asarray(d["y"], dtype="float32")[None, :, :]
            v = np.asarray(d["valido"], dtype="float32")[None, :, :] if "valido" in d else np.ones_like(y)

        v_2d = v[0]
        if self.prep is not None:
            X = self.prep.aplicar(X_b, self.idx, valido=v_2d)
            hand = self.prep.extrair_hand_bruto(X_b) if retornar_hand else None
        else:
            X = X_b[self.idx]
            if MASCARAR_ENTRADA_VALIDO:
                X = np.where((v_2d > 0.5)[None, :, :], X, 0.0)
            hand = None

        if self.treino and AUGMENTACAO_GEOMETRICA:
            k_rot = int(self.rng.randint(0, 4))
            if k_rot > 0:
                X = np.rot90(X, k=k_rot, axes=(1, 2)).copy()
                y = np.rot90(y, k=k_rot, axes=(1, 2)).copy()
                v = np.rot90(v, k=k_rot, axes=(1, 2)).copy()
                if hand is not None:
                    hand = np.rot90(hand, k=k_rot, axes=(0, 1)).copy()
            if self.rng.rand() < 0.5:
                X = np.flip(X, axis=2).copy()
                y = np.flip(y, axis=2).copy()
                v = np.flip(v, axis=2).copy()
                if hand is not None:
                    hand = np.flip(hand, axis=1).copy()
            if self.rng.rand() < 0.5:
                X = np.flip(X, axis=1).copy()
                y = np.flip(y, axis=1).copy()
                v = np.flip(v, axis=1).copy()
                if hand is not None:
                    hand = np.flip(hand, axis=0).copy()

        if retornar_hand:
            return X.astype("float32"), y.astype("float32"), v.astype("float32"), hand
        return X.astype("float32"), y.astype("float32"), v.astype("float32")

    def lotes(self, tamanho, por_epoca=None):
        if self.treino:
            n = por_epoca or max(1, len(self.arquivos) // tamanho)
            for _ in range(n):
                esc = []
                for _ in range(tamanho):
                    quer = self.rng.rand() < FRAC_MOLHADO_NO_LOTE
                    fonte = (self.molhados if (quer and self.molhados) else (self.secos or self.molhados))
                    esc.append(fonte[self.rng.randint(len(fonte))])
                yield self._montar(esc)
        else:
            for i in range(0, len(self.arquivos), tamanho):
                yield self._montar(self.arquivos[i:i + tamanho])

    def _montar(self, caminhos):
        Xs, ys, vs = [], [], []
        for c in caminhos:
            X, y, v = self.ler(c)
            Xs.append(X); ys.append(y); vs.append(v)
        return (np.stack(Xs), np.stack(ys), np.stack(vs))


def plotar_curvas(hist, melhor_ep, caminho_png, titulo):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ep = np.arange(1, len(hist["perda_treino"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    axes[0].plot(ep, hist["perda_treino"], label="treino")
    axes[0].plot(ep, hist["perda_val"], label="validacao")
    axes[0].axvline(melhor_ep, color="#d97706", linestyle="--", alpha=0.8, label=f"melhor (ep {melhor_ep})")
    axes[0].set_title("Perda por Época")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Perda")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].plot(ep, hist["iou_val"], color="#0284c7", label="IoU val")
    axes[1].axvline(melhor_ep, color="#d97706", linestyle="--", alpha=0.8, label=f"melhor (ep {melhor_ep})")
    axes[1].set_title("IoU de Validação por Época")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("IoU")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(titulo)
    plt.tight_layout()
    plt.savefig(caminho_png, dpi=150)
    plt.close(fig)


def treinar(exp, arquivos_por_conjunto, canais, usar, destino, prep=None):
    import torch
    torch.manual_seed(SEMENTE)
    np.random.seed(SEMENTE)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if prep is not None:
        idx = indices_dos_canais_expandidos(prep.nomes_canais_expandidos(), usar, USAR_ONEHOT_LULC)
    else:
        idx = [i for i, c in enumerate(canais) if c in usar]

    rede = construir_rede(len(idx)).to(dev)
    n_par = sum(p.numel() for p in rede.parameters())
    cam = os.path.join(destino, "%s.pth" % exp)
    cam_curvas = os.path.join(destino, "%s_curvas.png" % exp)

    if os.path.exists(cam):
        print(f"  [CHECKPOINT] Modelo '{exp}' já existe em {cam}. Pulando treinamento.")
        ck = torch.load(cam, map_location=dev, weights_only=False)
        rede.load_state_dict(ck["modelo"])
        rede.eval()
        if "historico" in ck and not os.path.exists(cam_curvas):
            plotar_curvas(ck["historico"], ck.get("epoca", 1), cam_curvas, f"{exp} ({ARQUITETURA})")
        return rede, dev, idx

    print("  %s [%s]: %d canais, %.2f M parametros, %s" % (
        exp, ARQUITETURA, len(idx), n_par / 1e6, dev))

    tr = LoteDePatches(arquivos_por_conjunto["treino"], idx, True, preprocessador=prep)
    va = LoteDePatches(arquivos_por_conjunto["validacao"], idx, False, preprocessador=prep)
    opt = torch.optim.AdamW(rede.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCAS)

    hist = {"perda_treino": [], "perda_val": [], "iou_val": []}
    melhor_score = -1.0 if SALVAR_POR == "iou_val" else 1e9
    melhor_ep, espera = 0, 0

    for ep in range(EPOCAS):
        t0 = time.time()
        rede.train()
        soma, n = 0.0, 0
        for X, y, v in tr.lotes(LOTE):
            X = torch.from_numpy(X).to(dev)
            y = torch.from_numpy(y).to(dev)
            v = torch.from_numpy(v).to(dev)
            opt.zero_grad(set_to_none=True)
            perda = calcular_perda(rede(X), y, v)
            if not torch.isfinite(perda):
                continue
            perda.backward()
            torch.nn.utils.clip_grad_norm_(rede.parameters(), 1.0)
            opt.step()
            soma += float(perda) * X.shape[0]
            n += X.shape[0]
        p_tr = soma / max(1, n)

        rede.eval()
        soma_v, n_v, ious_ep = 0.0, 0, []
        with torch.no_grad():
            for X, y, v in va.lotes(LOTE):
                X = torch.from_numpy(X).to(dev)
                y = torch.from_numpy(y).to(dev)
                v = torch.from_numpy(v).to(dev)
                logits = rede(X)
                perda = calcular_perda(logits, y, v)
                if torch.isfinite(perda):
                    soma_v += float(perda) * X.shape[0]
                    n_v += X.shape[0]
                    ious_ep.append(iou_rapida_lote(logits, y, v, limiar=0.30))
        p_va = soma_v / max(1, n_v)
        iou_va = float(np.mean(ious_ep)) if ious_ep else 0.0
        sched.step()

        hist["perda_treino"].append(float(p_tr))
        hist["perda_val"].append(float(p_va))
        hist["iou_val"].append(float(iou_va))

        melhorou = (iou_va > melhor_score + 1e-4) if SALVAR_POR == "iou_val" else (p_va < melhor_score - 1e-4)
        marca = ""
        if melhorou:
            melhor_score = iou_va if SALVAR_POR == "iou_val" else p_va
            melhor_ep, espera = ep + 1, 0
            torch.save({
                "modelo": rede.state_dict(),
                "canais": list(usar),
                "epoca": ep + 1,
                "perda_val": p_va,
                "iou_val": iou_va,
                "historico": hist,
            }, cam)
            marca = "  <- salvo"
        else:
            espera += 1

        print("    ep %3d/%d  treino %.4f  val %.4f  iou_val %.4f  %4.1fs%s"
              % (ep + 1, EPOCAS, p_tr, p_va, iou_va, time.time() - t0, marca))
        if espera >= PACIENCIA:
            print("    parada antecipada na epoca %d (melhor foi a %d)" % (ep + 1, melhor_ep))
            break

    ck = torch.load(cam, map_location=dev, weights_only=False)
    rede.load_state_dict(ck["modelo"])
    rede.eval()
    plotar_curvas(hist, ck.get("epoca", melhor_ep or 1), cam_curvas, f"{exp} ({ARQUITETURA})")
    return rede, dev, idx


def prever(rede, dev, arquivos, idx, prep=None):
    import torch
    probs, alvos, validos, hands = [], [], [], []
    ds = LoteDePatches(arquivos, idx, False, preprocessador=prep, min_frac_valida=0.0)
    with torch.no_grad():
        for i in range(0, len(ds.arquivos), LOTE):
            batch_arqs = ds.arquivos[i:i + LOTE]
            Xs, ys, vs, hs = [], [], [], []
            for c in batch_arqs:
                X, y, v, h = ds.ler(c, retornar_hand=True)
                Xs.append(X); ys.append(y); vs.append(v); hs.append(h)
            p = torch.sigmoid(rede(torch.from_numpy(np.stack(Xs)).to(dev))).cpu().numpy()
            for j in range(p.shape[0]):
                v_arr = np.asarray(vs[j])
                v_2d = v_arr[0] if v_arr.ndim == 3 else v_arr
                v_mask = (v_2d > 0.5).astype("float32")

                y_arr = np.asarray(ys[j])
                y_2d = y_arr[0] if y_arr.ndim == 3 else y_arr

                probs.append(p[j, 0] * v_mask)
                alvos.append(y_2d)
                validos.append(v_2d)
                hands.append(hs[j])
    return probs, alvos, validos, hands


# =============================================================================
# 5. AVALIAÇÃO, GRÁFICOS E RESULTADOS
# =============================================================================

def avaliar(probs, alvos, validos, limiar, exp, conjunto, canais_txt):
    tp = fp = fn = tn = 0
    for p, a, v in zip(probs, alvos, validos):
        c = contar(np.asarray(p) >= limiar, a, v)
        tp += c[0]; fp += c[1]; fn += c[2]; tn += c[3]
    m = metricas(tp, fp, fn, tn)
    lo, hi = ic_iou(probs, alvos, validos, limiar)
    m.update({"experimento": exp, "conjunto": conjunto, "limiar": limiar,
              "canais": canais_txt, "iou_ic95_lo": lo, "iou_ic95_hi": hi,
              "n_patches": len(probs)})
    print("      %-14s IoU %.4f [%.4f-%.4f]  F1 %.4f  prec %.4f  rec %.4f"
          "  molhou %.1f%% (real %.1f%%)"
          % (conjunto, m["iou"], lo, hi, m["f1"], m["precisao"], m["recall"],
             100.0 * m["frac_prevista"], 100.0 * m["prevalencia"]))
    return m


def salvar_mascaras_exemplo(exp, conjunto, probs, alvos, validos, limiar, destino,
                           n_exemplos=N_AMOSTRAS_MASCARA):
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
    except ImportError:
        return

    if not probs:
        return

    scores = [float((((np.asarray(a) > 0.5) & (np.asarray(v) > 0.5)).sum()) +
                    (((np.asarray(p) >= limiar) & (np.asarray(v) > 0.5)).sum()))
              for p, a, v in zip(probs, alvos, validos)]
    ordem = np.argsort(scores)[::-1][:n_exemplos]

    pasta_fig = os.path.join(destino, "figuras_mascaras")
    os.makedirs(pasta_fig, exist_ok=True)
    cmap_erro = ListedColormap(["#e5e7eb", "#16a34a", "#f97316", "#dc2626", "#111827"])

    for rank, i in enumerate(ordem):
        v_bool = np.asarray(validos[i], dtype="float32") > 0.5
        a_bool = (np.asarray(alvos[i], dtype="float32") > 0.5) & v_bool
        p_val = np.where(v_bool, np.asarray(probs[i], dtype="float32"), 0.0)
        pred_bin = (p_val >= limiar) & v_bool

        err = np.zeros_like(a_bool, dtype="int32")
        err[pred_bin & a_bool] = 1
        err[pred_bin & (~a_bool)] = 2
        err[(~pred_bin) & a_bool] = 3
        err[~v_bool] = 4

        fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.5))
        axes[0].imshow(v_bool.astype("float32"), cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("Máscara Válida")

        axes[1].imshow(np.where(v_bool, a_bool.astype("float32"), np.nan), cmap="Blues", vmin=0, vmax=1)
        axes[1].set_title("GT (≥0.30m, >50%)")

        axes[2].imshow(np.where(v_bool, p_val, np.nan), cmap="magma", vmin=0, vmax=1)
        axes[2].set_title(f"Prob. Válida (lim={limiar:.2f})")

        axes[3].imshow(err, cmap=cmap_erro, vmin=0, vmax=4)
        axes[3].set_title("Erro (1:TP 2:FP 3:FN 4:Inv)")

        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(f"{exp} | {conjunto} | amostra #{rank + 1} (idx {i})")
        plt.tight_layout()
        plt.savefig(os.path.join(pasta_fig, f"{exp}_{conjunto}_ex{rank + 1}.png"), dpi=140)
        plt.close(fig)


def salvar_grafico_comparativo(linhas, destino):
    try:
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError:
        return

    if not linhas:
        return

    df = pd.DataFrame(linhas)
    conjuntos_ordem = ["validacao", "teste_tempo", "teste_espaco", "teste_ambos"]
    conjuntos_presentes = [c for c in conjuntos_ordem if c in df["conjunto"].unique()]
    if not conjuntos_presentes:
        return

    exps = list(dict.fromkeys(df["experimento"].tolist()))
    if not exps:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))
    x = np.arange(len(exps))
    largura = 0.8 / max(1, len(conjuntos_presentes))

    for k, conj in enumerate(conjuntos_presentes):
        sub = df[df["conjunto"] == conj].set_index("experimento")
        ious = [float(sub.loc[e, "iou"]) if e in sub.index else 0.0 for e in exps]
        f1s = [float(sub.loc[e, "f1"]) if e in sub.index else 0.0 for e in exps]
        pos = x + (k - (len(conjuntos_presentes) - 1) / 2.0) * largura

        axes[0].bar(pos, ious, width=largura, label=conj)
        axes[1].bar(pos, f1s, width=largura, label=conj)

    axes[0].set_title("Comparação de IoU por Experimento")
    axes[0].set_ylabel("IoU")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(exps, rotation=35, ha="right", fontsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].set_title("Comparação de F1-Score por Experimento")
    axes[1].set_ylabel("F1-Score")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(exps, rotation=35, ha="right", fontsize=8)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(destino, "comparacao_experimentos.png"), dpi=160)
    plt.close(fig)


def gravar(linhas, destino):
    campos = ["experimento", "conjunto", "limiar", "teto_hand_m", "iou",
              "iou_ic95_lo", "iou_ic95_hi", "f1", "precisao", "recall",
              "frac_prevista", "prevalencia", "acuracia", "n_patches",
              "tp", "fp", "fn", "tn", "canais"]
    with open(os.path.join(destino, "resultados.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        for r in linhas:
            w.writerow(r)
    salvar_grafico_comparativo(linhas, destino)


def carregar_itens(dados=DADOS):
    man = json.load(open(os.path.join(dados, "manifest.json"), encoding="utf-8"))
    chuva = {r["data"]: r.get("chuva_total_mm_media", 0.0) for r in man["datas"]}
    itens = []
    for cam in sorted(glob.glob(os.path.join(dados, "patches", "*.npz"))):
        b = os.path.basename(cam)[:-4]
        try:
            data, sy, sx = b.split("_")
            y0, x0 = int(sy[1:]), int(sx[1:])
        except ValueError:
            continue
        itens.append((cam, data, y0, x0, chuva.get(data, 0.0)))
    if not itens:
        raise SystemExit("Nenhum patch encontrado.")
    return man, itens


def main():
    os.makedirs(DESTINO, exist_ok=True)
    man, itens = carregar_itens()
    canais = man["canais"]
    print(f"{len(itens)} patches carregados. Canais: {', '.join(canais)}")

    saida, _, _ = montar_split(itens)
    auditar_splits(saida)

    prep = PreProcessadorCanais(canais, man, usar_onehot_lulc=USAR_ONEHOT_LULC,
                                canais_log1p=CANAIS_LOG1P).ajustar_no_treino(saida["treino"])
    linhas = []

    forma = tuple(man["grade"]["forma"])
    lado = int(man["patch"]["tamanho"])
    freq = climatologia_na_grade(saida["treino"], forma, lado)
    conjuntos = {c: saida[c] for c in ("validacao", "teste_tempo", "teste_espaco", "teste_ambos") if saida.get(c)}

    # Baselines
    todos_idx_brutos = list(range(len(canais)))
    cache = {}
    for c, arqs in conjuntos.items():
        d = LoteDePatches(arqs, todos_idx_brutos, False, preprocessador=None, min_frac_valida=0.0)
        Xs, ys, vs = [], [], []
        for X, y, v in d.lotes(LOTE):
            for i in range(X.shape[0]):
                Xs.append(X[i]); ys.append(y[i, 0]); vs.append(v[i, 0])
        cache[c] = (Xs, ys, vs, list(arqs))

    for nome, f_prev in [
        ("0_tudo_seco", lambda Xs, aq: prever_constante(Xs[0].shape[1:], 0.0, len(Xs))),
        ("0_climatologia", lambda Xs, aq: prever_climatologia(freq, aq, lado)),
    ]:
        Xv, yv, vv, av = cache["validacao"]
        t, _ = melhor_limiar(f_prev(Xv, av), yv, vv)
        for c in conjuntos:
            Xs, ys, vs, aq = cache[c]
            row = avaliar(f_prev(Xs, aq), ys, vs, t, nome, c, "")
            row["teto_hand_m"] = ""
            linhas.append(row)

    # Ablações
    # Ablações (todas as combinações de canais com a arquitetura configurada)
    for nome, usar in experimentos(canais):
        print("\n" + "=" * 70)
        print("MODELO %s (%s)" % (nome, ARQUITETURA))
        print("=" * 70)
        rede, dev, idx = treinar(nome, saida, canais, usar, DESTINO, prep=prep)
        pv, yv, vv, hv = prever(rede, dev, saida["validacao"], idx, prep=prep)
        t, h_best, m_val = calibrar_limiar_e_hand(pv, yv, vv, hv)
        print("  limiar val: %.2f | filtro HAND val: %s (IoU %.4f)"
              % (t, f"{h_best:.1f}m" if h_best is not None else "nenhum", m_val))
        for c in conjuntos:
            ps, ys, vs, hs = prever(rede, dev, saida[c], idx, prep=prep)
            ps_eval = aplicar_filtro_hand(ps, hs, h_best) if h_best is not None else ps
            row = avaliar(ps_eval, ys, vs, t, nome, c, " ".join(usar))
            row["teto_hand_m"] = "" if h_best is None else h_best
            linhas.append(row)
            salvar_mascaras_exemplo(nome, c, ps_eval, ys, vs, t, DESTINO)
        gravar(linhas, DESTINO)

    print(f"\n[SUCESSO] Processo finalizado! Resultados e gráficos em: {DESTINO}")
    return 0


if __name__ == "__main__":
    main()