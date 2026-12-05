"""Широкий скрин ВСЕЙ библиотеки признаков под БИНАРНУЮ мета-метку классификатора.

Зачем. fx29 отбирался IC-скрином под РЕГРЕССИОННЫЙ таргет; диагностика 2026-08-05 показала,
что ранжирование под бинарную метку расходится (Спирмен рангов 0.565, топ-10 совпадает 6/10):
`time` уходит вниз, волатильность — в топ. IC (Спирмен) видит только монотонные связи, поэтому
признаки с немонотонной связью прошлый отбор отсёк вслепую. Здесь считаются метрики,
пригодные для классификации: |AUC−0.5| (монотонная разделяющая способность) и MI (любая, в т.ч.
немонотонная зависимость).

⚠️ ПРЕ-РЕГИСТРАЦИЯ (объявлено ДО прогона, journal 2026-08-05):
  • Скрин считается ТОЛЬКО на 2024+2025. H1-2026 (контроль) в отборе не участвует.
  • Порог решения на money-прогоны: найден признак вне fx29 с |AUC−0.5| ≥ 0.10 (текущий максимум
    по fx29 = 0.075) И согласованным знаком эффекта на обоих периодах по отдельности.
  • Признак, сильный только на одном годе, считается шумом независимо от общего значения —
    поэтому AUC печатается ещё и отдельно по 2024 и по 2025.
  • Урок v18_fi (bt +45% → live −54%): переотбор признаков под метку — самостоятельная ось
    подгонки. Результат скрина — кандидаты, а не готовый фичсет.

Usage (в контейнере freqtrade): python3 sol_wide_feat_screen.py
"""
from __future__ import annotations

import json
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import talib.abstract as ta  # noqa: E402
from sklearn.feature_selection import mutual_info_classif  # noqa: E402

SNAP = "/freqtrade/user_data/strategies_sol"
sys.path.insert(0, SNAP)

USER = "/freqtrade/user_data"
CFG = f"{USER}/configs/sol/sol_cls_spw25_t050_s42.json"
SL_M, TP_M, H = 1.5, 3.0, 24
DECISION_AUC = 0.10  # пре-зарегистрированный порог решения


def ichimoku_gates(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """1:1 с `IchimokuSOL._ichimoku_gates`."""
    h, l, c = df["high"], df["low"], df["close"]
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2.0
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2.0
    sa, sb = (tenkan + kijun) / 2.0, (h.rolling(52).max() + l.rolling(52).min()) / 2.0
    top = pd.concat([sa.shift(26), sb.shift(26)], axis=1).max(axis=1)
    bot = pd.concat([sa.shift(26), sb.shift(26)], axis=1).min(axis=1)
    return ((c > top) & (tenkan > kijun) & (c > c.shift(26)),
            (c < bot) & (tenkan < kijun) & (c < c.shift(26)))


def build_binary_label(df: pd.DataFrame, gl: np.ndarray, gs: np.ndarray) -> np.ndarray:
    """Бинарная мета-метка 'tp' на паттерн-барах (конструкция движка, mode='binary')."""
    close, high, low = (df[c].to_numpy(float) for c in ("close", "high", "low"))
    atr = ta.ATR(df, timeperiod=14).to_numpy(float)
    n = len(df)
    y = np.full(n, np.nan)
    for t in range(n - H):
        if not (gl[t] or gs[t]):
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        entry, risk = close[t], SL_M * a
        hi, lo = high[t + 1: t + H + 1], low[t + 1: t + H + 1]
        if gl[t]:
            tp_h, sl_h = hi >= entry + TP_M * a, lo <= entry - risk
        else:
            tp_h, sl_h = lo <= entry - TP_M * a, hi >= entry + risk
        tp_i = int(np.argmax(tp_h)) if tp_h.any() else H + 1
        sl_i = int(np.argmax(sl_h)) if sl_h.any() else H + 1
        y[t] = 1.0 if (tp_i < sl_i and tp_i <= H) else 0.0
    return y


def auc_of(p: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(p) & np.isfinite(y)
    p, y = p[m], y[m]
    if len(p) < 100:
        return float("nan")
    order = np.argsort(p)
    ranks = np.empty(len(p), float)
    ranks[order] = np.arange(1, len(p) + 1)
    npos, nneg = int(y.sum()), int((1 - y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    return (ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def main() -> None:
    fx29 = set(json.load(open(CFG))["freqai"]["feature_keep"])
    df = pd.read_feather(
        f"{USER}/data/binance/futures/SOL_USDT_USDT-1h-futures.feather")
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.set_index("date").sort_index()
    df = df[(df.index >= "2024-01-01") & (df.index < "2026-01-01")]  # H1-2026 исключён

    _gl, _gs = ichimoku_gates(df)
    gl, gs = _gl.fillna(False).to_numpy(bool), _gs.fillna(False).to_numpy(bool)
    y = build_binary_label(df, gl, gs)

    # сборка ВСЕХ доступных групп
    import glob as _glob
    import os
    mods = sorted(os.path.basename(p)[3:-3] for p in _glob.glob(f"{SNAP}/fl_*.py"))
    name_fix = {"time_features": "time"}   # имя группы в конфиге != имя модуля
    built: dict[str, pd.DataFrame] = {}
    skipped = []
    for m in mods:
        g = name_fix.get(m, m)
        try:
            built[g] = __import__(f"fl_{m}").build(df)
        except Exception as e:
            skipped.append(f"{g} ({type(e).__name__})")
    print(f"групп собрано: {len(built)} из {len(mods)}")
    if skipped:
        print(f"не собрались (нужны внешние данные): {', '.join(skipped)}")

    mask = np.isfinite(y)
    pat_idx = np.where(mask)[0]
    dates = df.index[pat_idx]
    is_2024 = np.asarray(dates < pd.Timestamp("2025-01-01", tz="UTC"))
    print(f"паттерн-баров с меткой: {len(pat_idx)} "
          f"(2024: {int(is_2024.sum())}, 2025: {int((~is_2024).sum())}), "
          f"доля 'tp' {100 * y[mask].mean():.1f}%\n")

    yv = y[mask]
    rows, X_cols, X_names = [], [], []
    for g, tbl in built.items():
        for name in tbl.columns:
            v = tbl[name].to_numpy(float)[pat_idx]
            if not np.isfinite(v).sum() > 500 or np.nanstd(v) == 0:
                continue
            a_all = auc_of(v, yv)
            a_24 = auc_of(v[is_2024], yv[is_2024])
            a_25 = auc_of(v[~is_2024], yv[~is_2024])
            if not np.isfinite(a_all):
                continue
            # согласованность: обе половины отклоняются от 0.5 в одну сторону
            stable = np.isfinite(a_24) and np.isfinite(a_25) and \
                (a_24 - 0.5) * (a_25 - 0.5) > 0
            rows.append({
                "feat": f"{g}__{name}", "auc": a_all, "d": abs(a_all - 0.5),
                "a24": a_24, "a25": a_25, "stable": stable,
                "in_fx29": f"{g}__{name}" in fx29,
            })
            X_cols.append(np.nan_to_num(v, nan=0.0))
            X_names.append(f"{g}__{name}")

    # MI (ловит немонотонные связи, которых IC-скрин не видел)
    print(f"признаков в скрине: {len(rows)}; считаю MI…")
    X = np.column_stack(X_cols)
    mi = mutual_info_classif(X, yv.astype(int), discrete_features=False,
                             random_state=42, n_neighbors=3)
    mi_map = dict(zip(X_names, mi))
    for r in rows:
        r["mi"] = mi_map.get(r["feat"], np.nan)

    res = pd.DataFrame(rows).sort_values("d", ascending=False)
    print(f"\n{'признак':<46}{'|AUC-.5|':>9}{'AUC24':>7}{'AUC25':>7}{'уст':>5}"
          f"{'MI':>8}{'fx29':>6}")
    for _, r in res.head(40).iterrows():
        print(f"{r['feat']:<46}{r['d']:>9.4f}{r['a24']:>7.3f}{r['a25']:>7.3f}"
              f"{'✓' if r['stable'] else '·':>5}{r['mi']:>8.4f}"
              f"{'✓' if r['in_fx29'] else '':>6}")

    print("\n— топ-15 по MI (немонотонные связи, которых IC-скрин не видел) —")
    for _, r in res.sort_values("mi", ascending=False).head(15).iterrows():
        print(f"{r['feat']:<46}{'MI=' + format(r['mi'], '.4f'):>12}"
              f"{'|AUC-.5|=' + format(r['d'], '.4f'):>20}"
              f"{'  fx29' if r['in_fx29'] else ''}")

    # ── пре-зарегистрированное решение ──
    cand = res[(res["d"] >= DECISION_AUC) & res["stable"] & ~res["in_fx29"]]
    best_fx29 = res[res["in_fx29"]]["d"].max()
    print(f"\n{'=' * 78}\nПРЕ-РЕГИСТРАЦИЯ: порог |AUC−0.5| ≥ {DECISION_AUC} + устойчивость по годам "
          f"+ вне fx29\nмаксимум внутри fx29 = {best_fx29:.4f}")
    if len(cand):
        print(f"КАНДИДАТОВ: {len(cand)} — порог решения ПРОЙДЕН")
        for _, r in cand.iterrows():
            print(f"  {r['feat']:<46}|AUC-.5|={r['d']:.4f} "
                  f"(24: {r['a24']:.3f}, 25: {r['a25']:.3f}) MI={r['mi']:.4f}")
    else:
        near = res[~res["in_fx29"] & res["stable"]].head(10)
        print("КАНДИДАТОВ НЕТ — порог решения НЕ пройден. Ближайшие вне fx29 (устойчивые):")
        for _, r in near.iterrows():
            print(f"  {r['feat']:<46}|AUC-.5|={r['d']:.4f} "
                  f"(24: {r['a24']:.3f}, 25: {r['a25']:.3f}) MI={r['mi']:.4f}")
    res.to_csv("/freqtrade/user_data/strategies_sol/sol_wide_screen.csv", index=False)
    print(f"\nполная таблица ({len(res)} признаков) → strategies_sol/sol_wide_screen.csv")


if __name__ == "__main__":
    main()
