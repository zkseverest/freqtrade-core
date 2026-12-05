"""Шаг 3 каскадной long-ветки: дерево УСЛОВНЫХ зависимостей на прогоне с режим-головой Ур.1.

Отличие от дерева Этапа 19 (плоская ветка): там переменными разбиения были только рыночные
признаки, предсказания режим-головы не существовало. Здесь дерево видит `pred_regime` —
OOF/тестовое предсказание Ур.1 каскада — наравне с контекстом, и потому может найти
зависимости, УСЛОВНЫЕ ПО РЕЖИМУ (та же механика, что дала карманы Этапа 10:
«эффект волатильности условен на режиме»).

Данные:
  • предсказания — `models/{identifier}/backtesting_predictions/*.feather` прогонов
    `ichi_clong_c1_{2024,solo,oos26}` (колонки `&-regime`, `&-trend_slope`, `&-mae`, tp/sl/timeout);
  • факт — мета-метка в R, порт `_meta_outcome_label` движка (sl 1.5 / tp 3.75 × ATR14, окно 24ч);
  • контекст — все fl-группы движка (те же имена `{group}__{col}`).

Обучение дерева: long-гейт бары 2024+2025. 2026H1 деревом НЕ ВИДЕН — только проверка переноса.

Запуск (в контейнере VPS-2):
  python3 /freqtrade/user_data/models/eth_clong_tree.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text

STRAT_DIR = os.environ.get("S1_STRAT_DIR", "/home/dev/trade/user-data-ai/strategies")
DATA = os.environ.get(
    "S1_DATA", "/home/dev/trade/user_data/data/binance/futures/ETH_USDT_USDT-1h-futures.feather")
MODELS = os.environ.get("CLONG_MODELS", "/freqtrade/user_data/models")
OUT_DIR = os.environ.get("S1_OUT", "/home/dev/trade/user-data-ai/artifacts/long_s1")
# Сторона ветки и префикс её конфигов (short-ветка: SIDE=short, PREFIX=ichi_cshort)
SIDE = os.environ.get("CLONG_SIDE", "long")
PREFIX = os.environ.get("CLONG_PREFIX", "ichi_clong")
IDENTS = [f"{PREFIX}_c1_2024", f"{PREFIX}_c1_solo", f"{PREFIX}_c1_oos26"]

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eth_long_s1_regime_select import build_features, gate_for, ic  # noqa: E402


def ichimoku_gate_long(df):  # noqa: D103 — совместимость с прежними импортами
    return gate_for(SIDE, df)

# Барьеры метки — 1:1 с конфигом ветки
META_H = 24
SL_MULT = 1.5
TP_MULT = 3.75
ATR_P = 14
MAX_DEPTH = 3
MIN_LEAF = 400


def atr_wilder(df: pd.DataFrame, period: int = ATR_P) -> pd.Series:
    """ATR по Уайлдеру — эквивалент talib.ATR, чтобы не тянуть talib в скрипт."""
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def meta_outcome_label(df: pd.DataFrame, gate: pd.Series, side: str = None) -> np.ndarray:
    """Порт `_meta_outcome_label` движка для стороны `side` (вне гейта — NaN, а не 0)."""
    side = side or SIDE
    n = len(df)
    close = df["close"].to_numpy(float)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    atr = atr_wilder(df).to_numpy(float)
    gl = gate.fillna(False).to_numpy(bool)
    rr = TP_MULT / SL_MULT
    is_long = side == "long"
    lab = np.full(n, np.nan)
    for t in range(n - META_H):
        if not gl[t]:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        entry, risk = close[t], SL_MULT * a
        hi = high[t + 1: t + META_H + 1]
        lo = low[t + 1: t + META_H + 1]
        if is_long:
            tp_hits, sl_hits = hi >= entry + TP_MULT * a, lo <= entry - risk
            end_r = (close[t + META_H] - entry) / risk
        else:
            tp_hits, sl_hits = lo <= entry - TP_MULT * a, hi >= entry + risk
            end_r = (entry - close[t + META_H]) / risk
        tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else META_H + 1
        sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else META_H + 1
        if tp_i < sl_i:
            lab[t] = rr
        elif sl_i <= tp_i and sl_i <= META_H:
            lab[t] = -1.0
        else:
            lab[t] = float(np.clip(end_r, -1.0, rr))
    return lab


def load_preds() -> pd.DataFrame:
    """Склейка предсказаний всех тестовых окон трёх прогонов ветки."""
    frames = []
    for ident in IDENTS:
        files = sorted(glob.glob(f"{MODELS}/{ident}/backtesting_predictions/*.feather"))
        if not files:
            print(f"  [нет предсказаний] {ident}")
            continue
        part = pd.concat([pd.read_feather(f) for f in files], ignore_index=True)
        print(f"  {ident}: окон {len(files)}, строк {len(part)}")
        frames.append(part)
    if not frames:
        raise SystemExit("предсказаний не найдено — прогоны шага 2 не завершены")
    p = pd.concat(frames, ignore_index=True).drop_duplicates(subset="date", keep="last")
    p["date"] = pd.to_datetime(p["date"], utc=True)
    return p.set_index("date").sort_index()


def leaf_report(tree: DecisionTreeRegressor, X: pd.DataFrame, names: list,
                parts: dict) -> pd.DataFrame:
    """Средний R и winrate каждого листа по периодам (2026H1 — проверка переноса)."""
    rows = []
    for tag, (Xp, yp) in parts.items():
        leaf = tree.apply(Xp[names].to_numpy())
        base_r, base_wr = yp.mean(), (yp > 0).mean()
        for lf in np.unique(leaf):
            m = leaf == lf
            rows.append({"leaf": int(lf), "period": tag, "n": int(m.sum()),
                         "mean_R": float(yp[m].mean()), "d_R": float(yp[m].mean() - base_r),
                         "WR": float((yp[m] > 0).mean()),
                         "d_WR_pp": float(((yp[m] > 0).mean() - base_wr) * 100)})
    return pd.DataFrame(rows)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    print("предсказания:")
    preds = load_preds()
    print(f"  итого баров с предсказанием: {len(preds)}  "
          f"({preds.index[0].date()} … {preds.index[-1].date()})")

    df = pd.read_feather(DATA)
    df.index = pd.DatetimeIndex(df["date"])
    gate = ichimoku_gate_long(df).fillna(False)
    y_all = pd.Series(meta_outcome_label(df, gate), index=df.index)

    print("сборка контекстных фич:")
    X_ctx = build_features(df[["date", "open", "high", "low", "close", "volume"]].copy())

    # Предсказание Ур.1 — полноправная переменная разбиения (ключевое отличие шага 3)
    X = X_ctx.join(preds[["&-regime", "&-trend_slope", "&-mae"]].rename(columns={
        "&-regime": "pred_regime", "&-trend_slope": "pred_meta", "&-mae": "pred_mae"}))

    m_base = gate & y_all.notna() & X["pred_regime"].notna()
    parts = {}
    for tag, a, b in (("2024", "2024-01-01", "2025-01-01"),
                      ("2025", "2025-01-01", "2026-01-01"),
                      ("2026H1", "2026-01-01", "2026-07-01")):
        m = m_base & (X.index >= a) & (X.index < b)
        parts[tag] = (X[m], y_all[m])
        print(f"  {tag}: {SIDE}-баров с предсказанием и меткой = {int(m.sum())}")

    # Диагностика голов ДО дерева: учится ли Ур.1 и учится ли мета Ур.2
    # (репер плоской long-меты Этапа 19: IC +0.042 / +0.195 / +0.188)
    print(f"\nIC предсказаний к факту (R) на {SIDE}-барах:")
    for head, col in (("Ур.1 &-regime", "pred_regime"), ("Ур.2 мета", "pred_meta"),
                      ("MAE-голова", "pred_mae")):
        vals = [f"{ic(parts[t][0][col], parts[t][1]):+.3f}" for t in
                ("2024", "2025", "2026H1")]
        print(f"  {head:16s} {' / '.join(vals)}")

    Xtr = pd.concat([parts["2024"][0], parts["2025"][0]])
    ytr = pd.concat([parts["2024"][1], parts["2025"][1]])
    names = [c for c in Xtr.columns if Xtr[c].notna().all()]
    print(f"переменных разбиения: {len(names)} (в т.ч. pred_regime/pred_meta/pred_mae)")
    print(f"обучение дерева на {len(ytr)} {SIDE}-барах 2024+2025; "
          f"база: mean_R={ytr.mean():+.4f} WR={(ytr > 0).mean() * 100:.1f}%")

    tree = DecisionTreeRegressor(max_depth=MAX_DEPTH, min_samples_leaf=MIN_LEAF,
                                 random_state=42)
    tree.fit(Xtr[names], ytr)
    rules = export_text(tree, feature_names=names, decimals=4)
    print("\n=== ДЕРЕВО ===\n" + rules)

    rep = leaf_report(tree, X, names, parts)
    rep.to_csv(f"{OUT_DIR}/c{SIDE}_tree_leaves.csv", index=False)
    piv = rep.pivot(index="leaf", columns="period", values=["n", "mean_R", "d_WR_pp"])
    print("\n=== ЛИСТЫ ПО ПЕРИОДАМ (2026H1 — проверка переноса) ===")
    print(piv.to_string())

    used = sorted({names[i] for i in tree.tree_.feature if i >= 0})
    with open(f"{OUT_DIR}/c{SIDE}_tree_rules.txt", "w") as fh:
        fh.write(rules + "\n\nиспользованные переменные: " + json.dumps(used, ensure_ascii=False))
    print("\nпеременные, вошедшие в разбиения:", used)
    print("pred_regime участвует в дереве:", "pred_regime" in used)


if __name__ == "__main__":
    main()
