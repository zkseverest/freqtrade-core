"""Скрин ДИНАМИКИ признаков: несут ли лаги/разности информацию сверх текущего уровня?

Идея (запрос пользователя): сократить базовый набор, но подать каждый признак с историей —
модель увидит не уровень, а динамику. В движке механизм есть (`dt_params.feature_lags` → копии
shift(1..N)), сейчас выключен (0).

⚠️ Технический нюанс, который здесь и проверяется. Сам лаг v[t−k] несёт почти ту же информацию,
что v[t] (автокорреляция высокая), а РАЗНОСТЬ v[t]−v[t−k] — принципиально другую. Дерево решений
разности само не построит: оно режет по порогам ОТДЕЛЬНЫХ колонок, а не по их комбинациям.
Поэтому если цель — динамика, эффективнее подавать явные разности, чем лаги. Скрин сравнивает:

  level    v[t]                — как сейчас
  lag_k    v[t−k]              — что даст feature_lags
  diff_k   v[t] − v[t−k]       — явная динамика (дерево так не умеет)
  rel_k    v[t]/v[t−k] − 1     — относительная динамика (для положительных величин)

⚠️ ПРЕ-РЕГИСТРАЦИЯ (объявлено ДО прогона):
  • Только 2024+2025, H1-2026 в отборе не участвует.
  • Порог решения на money-прогоны: динамическая форма даёт |AUC−0.5| ≥ 0.10 (максимум по всей
    библиотеке в форме level = 0.0752) ИЛИ прирост ≥ +0.02 над своей level-формой,
    при согласованном знаке на обоих годах.
  • Признак, сильный только на одном годе, — шум независимо от общего значения.

Usage (в контейнере freqtrade): python3 sol_dynamics_screen.py
"""
from __future__ import annotations

import json
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import talib.abstract as ta  # noqa: E402

SNAP = "/freqtrade/user_data/strategies_sol"
sys.path.insert(0, SNAP)

USER = "/freqtrade/user_data"
CFG = f"{USER}/configs/sol/sol_cls_spw25_t050_s42.json"
SL_M, TP_M, H = 1.5, 3.0, 24
LAGS = (1, 3, 6, 12)
DECISION_ABS, DECISION_GAIN = 0.10, 0.02


def ichimoku_gates(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    h, l, c = df["high"], df["low"], df["close"]
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2.0
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2.0
    sa, sb = (tenkan + kijun) / 2.0, (h.rolling(52).max() + l.rolling(52).min()) / 2.0
    top = pd.concat([sa.shift(26), sb.shift(26)], axis=1).max(axis=1)
    bot = pd.concat([sa.shift(26), sb.shift(26)], axis=1).min(axis=1)
    return ((c > top) & (tenkan > kijun) & (c > c.shift(26)),
            (c < bot) & (tenkan < kijun) & (c < c.shift(26)))


def build_binary_label(df: pd.DataFrame, gl: np.ndarray, gs: np.ndarray) -> np.ndarray:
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
    fx29 = json.load(open(CFG))["freqai"]["feature_keep"]
    df = pd.read_feather(
        f"{USER}/data/binance/futures/SOL_USDT_USDT-1h-futures.feather")
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.set_index("date").sort_index()
    df = df[(df.index >= "2024-01-01") & (df.index < "2026-01-01")]

    _gl, _gs = ichimoku_gates(df)
    gl, gs = _gl.fillna(False).to_numpy(bool), _gs.fillna(False).to_numpy(bool)
    y = build_binary_label(df, gl, gs)
    mask = np.isfinite(y)
    idx = np.where(mask)[0]
    dates = df.index[idx]
    is24 = np.asarray(dates < pd.Timestamp("2025-01-01", tz="UTC"))
    yv = y[mask]

    # кандидаты: fx29 + сильнейшие вне набора из широкого скрина
    extra = ["volatility__atr_28", "volatility__parkinson_30", "volatility__gk_vol_30",
             "volatility__realized_vol_30", "changepoint__cusum_align_fast_slow",
             "smart_money__eqh_dist_50", "strategy_metrics__ulcer_72"]
    feats = list(dict.fromkeys(fx29 + extra))
    name_fix = {"time": "fl_time_features"}
    built: dict[str, pd.DataFrame] = {}
    for g in sorted({f.split("__")[0] for f in feats}):
        try:
            built[g] = __import__(name_fix.get(g, f"fl_{g}")).build(df)
        except Exception as e:
            print(f"! группа {g}: {type(e).__name__}")

    print(f"паттерн-баров: {len(idx)} (2024: {int(is24.sum())}, 2025: {int((~is24).sum())}), "
          f"доля 'tp' {100 * yv.mean():.1f}%")
    print(f"признаков в скрине: {len(feats)}, формы: level, lag{LAGS}, diff{LAGS}, rel{LAGS}\n")

    rows = []
    for f in feats:
        g, name = f.split("__", 1)
        if g not in built or name not in built[g].columns:
            continue
        s = built[g][name].astype(float)
        base = s.to_numpy()[idx]
        if np.nanstd(base) == 0:
            continue
        a_lvl = auc_of(base, yv)
        d_lvl = abs(a_lvl - 0.5)
        variants = {"level": base}
        for k in LAGS:
            variants[f"lag{k}"] = s.shift(k).to_numpy()[idx]
            variants[f"diff{k}"] = (s - s.shift(k)).to_numpy()[idx]
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = (s / s.shift(k) - 1.0).replace([np.inf, -np.inf], np.nan)
            variants[f"rel{k}"] = rel.to_numpy()[idx]
        for form, v in variants.items():
            a = auc_of(v, yv)
            a24, a25 = auc_of(v[is24], yv[is24]), auc_of(v[~is24], yv[~is24])
            if not np.isfinite(a):
                continue
            stable = np.isfinite(a24) and np.isfinite(a25) and (a24 - 0.5) * (a25 - 0.5) > 0
            rows.append({"feat": f, "form": form, "d": abs(a - 0.5), "d_level": d_lvl,
                         "gain": abs(a - 0.5) - d_lvl, "a24": a24, "a25": a25,
                         "stable": stable})

    res = pd.DataFrame(rows)
    dyn = res[res["form"] != "level"]

    print("— ТОП-25 динамических форм по |AUC−0.5| —")
    print(f"{'признак':<42}{'форма':>8}{'|AUC-.5|':>10}{'level':>8}{'прирост':>9}{'уст':>5}")
    for _, r in dyn.sort_values("d", ascending=False).head(25).iterrows():
        print(f"{r['feat']:<42}{r['form']:>8}{r['d']:>10.4f}{r['d_level']:>8.4f}"
              f"{r['gain']:>+9.4f}{'✓' if r['stable'] else '·':>5}")

    print("\n— ТОП-20 по ПРИРОСТУ над своей level-формой (устойчивые) —")
    for _, r in dyn[dyn["stable"]].sort_values("gain", ascending=False).head(20).iterrows():
        print(f"{r['feat']:<42}{r['form']:>8}{r['d']:>10.4f}{r['d_level']:>8.4f}"
              f"{r['gain']:>+9.4f}  (24: {r['a24']:.3f}, 25: {r['a25']:.3f})")

    # средний прирост по типу формы — отвечает «лаги или разности?»
    print("\n— средний прирост по типу формы (устойчивые) —")
    dd = dyn[dyn["stable"]].copy()
    dd["kind"] = dd["form"].str.replace(r"\d+", "", regex=True)
    for kind, sub in dd.groupby("kind"):
        print(f"  {kind:<6} n={len(sub):>4}  средний прирост {sub['gain'].mean():+.4f}  "
              f"максимум {sub['gain'].max():+.4f}  доля с приростом>0: "
              f"{100 * (sub['gain'] > 0).mean():.0f}%")

    print(f"\n{'=' * 80}")
    cand = dyn[dyn["stable"] & ((dyn["d"] >= DECISION_ABS) | (dyn["gain"] >= DECISION_GAIN))]
    print(f"ПРЕ-РЕГИСТРАЦИЯ: |AUC−0.5| ≥ {DECISION_ABS} ИЛИ прирост ≥ +{DECISION_GAIN}, устойчиво")
    if len(cand):
        print(f"КАНДИДАТОВ: {len(cand)} — порог решения ПРОЙДЕН")
        for _, r in cand.sort_values("gain", ascending=False).head(20).iterrows():
            print(f"  {r['feat']:<42}{r['form']:>8} |AUC-.5|={r['d']:.4f} "
                  f"прирост {r['gain']:+.4f} (24: {r['a24']:.3f}, 25: {r['a25']:.3f})")
    else:
        print("КАНДИДАТОВ НЕТ — порог решения НЕ пройден")
    res.to_csv(f"{SNAP}/sol_dynamics_screen.csv", index=False)
    print(f"\nполная таблица ({len(res)} строк) → strategies_sol/sol_dynamics_screen.csv")


if __name__ == "__main__":
    main()
