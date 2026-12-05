"""Релевантность fx29 к РЕГРЕССИОННОЙ и БИНАРНОЙ мете — один и тот же набор признаков.

Вопрос: набор признаков, отобранный по IC под регрессионный таргет (исход в R), остаётся ли
пригодным для классификатора P(tp)? Если ранжирование признаков по двум меткам совпадает —
fx29 годится обеим моделям и отдельный отбор не нужен. Если расходится — появляется своя ось.

Обе метки считаются на ПАТТЕРН-БАРАХ (только там определена регрессионная: вне паттерна
она константа 0.0, а бинарная — реальный барьерный исход по направлению EMA20; это отдельное
конструктивное различие Э4↔Э5, зафиксировано в журнале).

Метрики:
  |ρ|  — |Спирмен| с регрессионной меткой (метрика отбора Feature Lab, по которой собран fx29)
  AUC  — площадь под ROC для бинарной метки (метрика классификатора), |AUC−0.5| сопоставимо с |ρ|

Usage (в контейнере freqtrade): python3 sol_feat_relevance.py
"""
from __future__ import annotations

import json
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import talib.abstract as ta  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

SNAP = "/freqtrade/user_data/strategies_sol"
sys.path.insert(0, SNAP)

USER = "/freqtrade/user_data"
CFG = f"{USER}/configs/sol/sol_cls_spw25_t050_s42.json"
SL_M, TP_M, H = 1.5, 3.0, 24
RR = TP_M / SL_M


def ichimoku_gates(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """1:1 с `IchimokuSOL._ichimoku_gates`."""
    h, l, c = df["high"], df["low"], df["close"]
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2.0
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2.0
    senkou_a = (tenkan + kijun) / 2.0
    senkou_b = (h.rolling(52).max() + l.rolling(52).min()) / 2.0
    top = pd.concat([senkou_a.shift(26), senkou_b.shift(26)], axis=1).max(axis=1)
    bot = pd.concat([senkou_a.shift(26), senkou_b.shift(26)], axis=1).min(axis=1)
    return ((c > top) & (tenkan > kijun) & (c > c.shift(26)),
            (c < bot) & (tenkan < kijun) & (c < c.shift(26)))


def build_labels(df: pd.DataFrame, gl: np.ndarray, gs: np.ndarray) -> tuple:
    """Регрессионная метка в R и бинарная 'tp' — обе по конструкции движка."""
    close, high, low = (df[c].to_numpy(float) for c in ("close", "high", "low"))
    atr = ta.ATR(df, timeperiod=14).to_numpy(float)
    n = len(df)
    reg, binr = np.full(n, np.nan), np.full(n, np.nan)
    for t in range(n - H):
        if not (gl[t] or gs[t]):
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        entry, risk = close[t], SL_M * a
        hi, lo = high[t + 1: t + H + 1], low[t + 1: t + H + 1]
        if gl[t]:
            tp_hits, sl_hits = hi >= entry + TP_M * a, lo <= entry - risk
            end_r = (close[t + H] - entry) / risk
        else:
            tp_hits, sl_hits = lo <= entry - TP_M * a, hi >= entry + risk
            end_r = (entry - close[t + H]) / risk
        tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else H + 1
        sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else H + 1
        if tp_i < sl_i:
            reg[t], binr[t] = RR, 1.0
        elif sl_i <= tp_i and sl_i <= H:
            reg[t], binr[t] = -1.0, 0.0
        else:
            reg[t], binr[t] = float(np.clip(end_r, -1.0, RR)), 0.0
    return reg, binr


def auc_of(p: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(p)
    ranks = np.empty(len(p), float)
    ranks[order] = np.arange(1, len(p) + 1)
    npos, nneg = int(y.sum()), int((1 - y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    return (ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def main() -> None:
    feats = json.load(open(CFG))["freqai"]["feature_keep"]
    df = pd.read_feather(
        f"{USER}/data/binance/futures/SOL_USDT_USDT-1h-futures.feather")
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.set_index("date").sort_index()
    df = df[(df.index >= "2024-01-01") & (df.index < "2026-01-01")]

    _gl, _gs = ichimoku_gates(df)
    gl, gs = _gl.fillna(False).to_numpy(bool), _gs.fillna(False).to_numpy(bool)
    reg, binr = build_labels(df, gl, gs)

    # сборка групп (те же fl_-модули, что использует движок)
    # имя группы в конфиге != имя модуля только для time (fl_time_features)
    mod_name = {"time": "fl_time_features"}
    groups = sorted({f.split("__")[0] for f in feats})
    built: dict[str, pd.DataFrame] = {}
    for g in groups:
        try:
            mod = __import__(mod_name.get(g, f"fl_{g}"))
            built[g] = mod.build(df)
        except Exception as e:  # группа не собралась — признаки из неё пропускаем
            print(f"! группа {g}: {type(e).__name__}: {e}")

    mask = np.isfinite(reg) & np.isfinite(binr)
    print(f"\nпаттерн-баров с определённой меткой: {int(mask.sum())} "
          f"(доля 'tp' {100 * binr[mask].mean():.1f}%)\n")
    rows = []
    for f in feats:
        g, name = f.split("__", 1)
        if g not in built or name not in built[g].columns:
            print(f"! признак {f} не найден")
            continue
        v = built[g][name].to_numpy(float)
        m = mask & np.isfinite(v)
        if m.sum() < 200 or np.nanstd(v[m]) == 0:
            continue
        rho = spearmanr(v[m], reg[m]).statistic
        auc = auc_of(v[m], binr[m])
        rows.append((f, abs(rho), abs(auc - 0.5), rho, auc))

    rows.sort(key=lambda r: -r[1])
    print(f"{'признак':<44}{'|ρ| рег':>9}{'|AUC-.5| бин':>13}{'ранг рег':>10}{'ранг бин':>10}")
    by_reg = {r[0]: i + 1 for i, r in enumerate(rows)}
    by_bin = {r[0]: i + 1 for i, r in enumerate(sorted(rows, key=lambda r: -r[2]))}
    for f, arho, aauc, rho, auc in rows:
        print(f"{f:<44}{arho:>9.4f}{aauc:>13.4f}{by_reg[f]:>10}{by_bin[f]:>10}")

    r1 = np.array([by_reg[r[0]] for r in rows], float)
    r2 = np.array([by_bin[r[0]] for r in rows], float)
    print(f"\nСпирмен между РАНГАМИ двух метрик: {spearmanr(r1, r2).statistic:.3f} "
          f"(1.0 = наборы совпадают полностью)")
    top10_reg = {r[0] for r in rows[:10]}
    top10_bin = {r[0] for r in sorted(rows, key=lambda r: -r[2])[:10]}
    print(f"пересечение топ-10: {len(top10_reg & top10_bin)}/10")
    print("только в топ-10 бинарной:", sorted(top10_bin - top10_reg))


if __name__ == "__main__":
    main()
