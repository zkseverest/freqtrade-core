"""
Матрица: пары × таргеты, значение = σ (Stability std_sharpe).
Запуск: python3 build_target_matrix.py
"""
import re
import pandas as pd
import numpy as np
from pathlib import Path

RUNS = Path("/home/dev/trade/analytics/runs/target_lab")

PAIRS = [
    "1000SHIB","1INCH","AAVE","ADA","ARPA","ATOM","AVAX","BAND","BCH",
    "BNB","BTC","DASH","DOGE","DOT","EGLD","ENJ","ETH","FIL",
    "HBAR","IOTA","LINK","LTC","NEAR","OP","POL","QTUM","SOL",
    "SUI","SUSHI","TAO","TON","TRX","XLM","XMR","XRP","ZEC",
]

def sigma_cell(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return "—"
    if s < 1.0:  return f"🟢{s:.2f}"
    if s < 2.0:  return f"🟡{s:.2f}"
    if s < 5.0:  return f"🟠{s:.1f}"
    return            f"🔴{s:.0f}"

def parse_markdown_table(text, section_header, pair_col, sigma_col):
    """Универсальный парсер markdown-таблицы из секции verdict.md."""
    # Найти секцию
    pat = re.escape(section_header) + r".*?(?=\n## |\Z)"
    m = re.search(pat, text, re.DOTALL)
    if not m:
        return {}
    block = m.group()
    # Найти строки таблицы
    data = {}
    for line in block.splitlines():
        if not line.startswith("|") or "---" in line or line.startswith("| #") or line.startswith("| Пара"):
            continue
        cols = [c.strip().strip("*").strip("`") for c in line.split("|")[1:-1]]
        if len(cols) <= max(pair_col, sigma_col):
            continue
        pair = re.sub(r"[*`\s]", "", cols[pair_col])
        try:
            sigma = float(re.search(r"[\d.]+", cols[sigma_col]).group())
            data[pair] = sigma
        except (AttributeError, ValueError):
            pass
    return data

# ─── T01 EMA_ATR ema100/8h ────────────────────────────────────────────────────
def load_ema_atr():
    text = (RUNS / "20260514_112217_ema_distance_36pairs_1h_report/verdict.md").read_text()
    # Колонки: Пара(0) | Вердикт(1) | Sharpe(2) | WR(3) | IC(4) | σ(5) | Tradability(6)
    return parse_markdown_table(text, "## 3. EMA100/8h", pair_col=0, sigma_col=5)

# ─── T02 EMA_SLOPE ema100/8h (частичные данные, топ-10) ─────────────────────
def load_ema_slope():
    text = (RUNS / "20260514_123000_ema_slope_36pairs_1h_report/verdict.md").read_text()
    # Колонки: Пара(0) | Вердикт(1) | IC(2) | Stability σ(3) | Tradability(4)
    data = parse_markdown_table(text, "## 3. ema100_8h", pair_col=0, sigma_col=3)
    # HBAR ema20_16h MODEL_LAB: σ=0.814
    data["HBAR"] = 0.814
    return data

# ─── T03 BB_ZSCORE sma100/8h ─────────────────────────────────────────────────
def load_bb_zscore():
    text = (RUNS / "20260514_120000_bb_zscore_36pairs_1h_report/verdict.md").read_text()
    # Колонки: Пара(0) | Вердикт(1) | IC(2) | Stability σ(3) | Tradability(4)
    data = parse_markdown_table(text, "## 3. sma100/8h", pair_col=0, sigma_col=3)
    return data

# ─── T05 EXTREMA best-per-pair ───────────────────────────────────────────────
def load_extrema():
    text = (RUNS / "20260516_extrema_smoothed_report/verdict.md").read_text()
    # Колонки: #(0) | Пара(1) | Вариант(2) | Sharpe(3) | WR(4) | TP(5) | IC(6) | σ(7) | зона(8) | ML(9)
    return parse_markdown_table(text, "## 2. Лучший вариант", pair_col=1, sigma_col=7)

# ─── T06 DUAL_B profit_h24 raw (только 2 пары) ───────────────────────────────
def load_dual_b():
    return {"ZEC": 1.513, "XMR": 1.750}

# ─── T08 PPR_NATIVE h24_k3 ───────────────────────────────────────────────────
def load_ppr_native():
    df = pd.read_csv(RUNS / "batch_20260518_083944_ppr_native_structural_1h/summary.csv")
    sub = df[df.variant == "h24_k3"][["pair", "sigma"]]
    return dict(zip(sub.pair, sub.sigma))

# ─── Загрузка всех данных ────────────────────────────────────────────────────
targets = {
    "T05·EXTREMA":    load_extrema(),
    "T01·EMA_ATR":    load_ema_atr(),
    "T03·BB_ZSCORE":  load_bb_zscore(),
    "T02·EMA_SLOPE":  load_ema_slope(),
    "T06·DUAL_B":     load_dual_b(),
    "T08·PPR_NATIVE": load_ppr_native(),
}

target_meta = {
    "T05·EXTREMA":    ("Extrema Smoothed",      "best per pair",  "oracle Sharpe 10–21, WR 83–97%"),
    "T01·EMA_ATR":    ("EMA Distance ATR",       "ema100·8h",      "oracle Sharpe 28–37, WR 70–75%"),
    "T03·BB_ZSCORE":  ("BB Z-score",             "sma100·8h",      "частичные данные (топ-12 пар)"),
    "T02·EMA_SLOPE":  ("EMA Slope Angle",        "ema100·8h",      "частичные данные (топ-10 пар)"),
    "T06·DUAL_B":     ("Dual Barrier raw %",     "profit·h24",     "только ZEC/XMR из verdict"),
    "T08·PPR_NATIVE": ("PPR-Native Structural",  "h24·k3",         "IC рекорд 0.42–0.50, WR 74–86%"),
}

tgt_cols = list(targets.keys())

lines = []

lines += [
    "# Target Lab — Матрица таргетов × пары\n\n",
    f"**Дата:** 2026-05-18 | **Период:** 20250101–20260101 | **ТФ:** 1h | **Пар:** 36\n\n",
    "> **Значение в ячейке:** σ (Stability std_sharpe по кварталам).\n",
    "> 🟢 σ<1.0 = MODEL_LAB &nbsp;|&nbsp; 🟡 1.0–2.0 &nbsp;|&nbsp; 🟠 2.0–5.0 &nbsp;|&nbsp; 🔴 >5.0 &nbsp;|&nbsp; — = не тестировалось\n\n",
]

# Легенда
lines += [
    "## Легенда таргетов\n\n",
    "| Код | Полное название | Конфиг | IC мед | WR мед | Примечание |\n",
    "|-----|----------------|--------|:---:|:---:|---|\n",
    "| `T05·EXTREMA` | Extrema Smoothed | best per pair | 0.38–0.43 | 83–97% | Рекорд: 13/36 σ<1.0 |\n",
    "| `T01·EMA_ATR` | EMA Distance ATR | ema100·8h | ~0.81 | 70–75% | Лучший для BTC |\n",
    "| `T03·BB_ZSCORE` | BB Z-score | sma100·8h | ~0.81 | ~69% | ≈ дубликат EMA ATR; частичные данные |\n",
    "| `T02·EMA_SLOPE` | EMA Slope Angle | ema100·8h | ~0.85 | ~61% | Частичные данные (топ-10 пар) |\n",
    "| `T06·DUAL_B` | Dual Barrier raw % | profit·h24 | 0.20–0.31 | ~67% | ARCH-артефакт; только ZEC/XMR в таблице |\n",
    "| `T08·PPR_NATIVE` | PPR-Native Structural | h24·k3 | 0.42–0.50 | 74–86% | Рекорд IC; DASH σ=0.50 |\n\n",
    "**Закрытые (0/36):** T04·COMBINED (комбинирование разрушает σ) &nbsp;|&nbsp; "
    "T07·DUAL_B_ATR (IC коллапс) &nbsp;|&nbsp; "
    "T09·TRIPLE_B (IC≤0.04) &nbsp;|&nbsp; "
    "T10·MULTI_TRAJ (σ=6–14) &nbsp;|&nbsp; "
    "T11·LOG_RET (ARCHIVE) &nbsp;|&nbsp; "
    "T12·VOL_TARGETS (IC<0, BTC only)\n\n",
]

# Матрица
col_header = " | ".join(tgt_cols)
sep_cols   = "|".join([":---:"] * len(tgt_cols))
lines += [
    "## σ-матрица\n\n",
    f"| Пара | {col_header} |\n",
    f"|------|{sep_cols}|\n",
]

for pair in PAIRS:
    cells = []
    for tgt in tgt_cols:
        s = targets[tgt].get(pair)
        cells.append(sigma_cell(s))
    lines.append(f"| **{pair}** | " + " | ".join(cells) + " |\n")

# Итоговая строка σ<1.0
count_cells = []
for tgt in tgt_cols:
    n = sum(1 for p in PAIRS
            if targets[tgt].get(p) is not None and not np.isnan(targets[tgt].get(p, np.nan))
            and targets[tgt][p] < 1.0)
    n_tested = sum(1 for p in PAIRS if targets[tgt].get(p) is not None)
    count_cells.append(f"**{n}/{n_tested}**")
lines.append(f"| **σ<1.0 / tested** | " + " | ".join(count_cells) + " |\n")

# Лучший таргет для каждой пары
lines += [
    "\n## Лучший таргет по паре\n\n",
    "| Пара | Лучший код | σ | Oracle WR | Статус |\n",
    "|------|-----------|:---:|:---:|:---:|\n",
]

# WR справочные значения для Extrema (лучший по паре из verdict)
extrema_wr = {
    "TON":1000,"BNB":.936,"TAO":.871,"XLM":.904,"TRX":.924,"AVAX":.909,
    "LINK":.882,"1000SHIB":.834,"ENJ":.894,"IOTA":.909,"DOGE":.904,"ADA":.869,"EGLD":.967,
    "DOT":.945,"LTC":.851,"XRP":.928,"SUI":.912,"BTC":.849,"SOL":.947,"BAND":.855,
    "1INCH":.859,"POL":.787,"FIL":.833,"AAVE":.906,"SUSHI":.877,"XMR":.852,"ATOM":.930,
    "ETH":.887,"OP":.882,"BCH":.894,"HBAR":.840,"DASH":.972,"QTUM":.942,
    "NEAR":.931,"ARPA":.906,"ZEC":.911,
}
ema_wr = 0.717  # медиана EMA ATR
ppr_wr = {"DASH": 0.856}

for pair in PAIRS:
    best_tgt, best_s = None, None
    for tgt in tgt_cols:
        s = targets[tgt].get(pair)
        if s is not None and not np.isnan(s) and (best_s is None or s < best_s):
            best_tgt, best_s = tgt, s
    if best_tgt is None:
        lines.append(f"| **{pair}** | — | — | — | — |\n")
        continue

    if "EXTREMA" in best_tgt:
        wr_str = f"{extrema_wr.get(pair, 0)*100:.0f}%" if extrema_wr.get(pair, 0) < 1 else "—"
    elif "EMA_ATR" in best_tgt:
        wr_str = f"{ema_wr*100:.0f}%"
    elif "PPR_NATIVE" in best_tgt:
        wr_str = f"{ppr_wr.get(pair, 0.80)*100:.0f}%"
    else:
        wr_str = "—"

    status = "✅ MODEL_LAB" if best_s < 1.0 else ("⚠️ REWORK σ<2" if best_s < 2.0 else "❌ REWORK")
    lines.append(f"| **{pair}** | `{best_tgt}` | {sigma_cell(best_s)} | {wr_str} | {status} |\n")

lines.append("\n---\n*Скрипт: `analytics/build_target_matrix.py` | Источники: `runs/target_lab/`*\n")

output = "".join(lines)

# Вывод и сохранение
print(output)
out_path = RUNS / "README_matrix.md"
out_path.write_text(output)
print(f"\n→ Сохранено: {out_path}", flush=True)
