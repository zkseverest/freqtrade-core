"""CUSUM-скрин (Этап 26, по запросу пользователя): есть ли ВООБЩЕ зависимость в CUSUM-признаках.

CUSUM (Прадо) — накопитель устойчивого хода: s⁺=max(0,s⁺+z), s⁻=min(0,s⁻+z) по
стандартизованной доходности z; событие при |s|>h, затем сброс. Здесь берём НЕ как фильтр
событий, а как ГРУППУ ПРИЗНАКОВ и проверяем деревом, несёт ли она структуру.

Признаки (3 порога h ∈ {1,2,3}σ × 6):
  spos, sneg, net(=spos+sneg), barssince(log1p, возраст последнего события),
  lastdir(±1), events50(частота событий за 50 баров).
Всё lookahead-safe: CUSUM на баре t использует доходности до t, стандартизация — rolling(72).

Три цели (lookahead ТОЛЬКО в цели):
  y_dir  — направление: forward-24ч доходность / ATR (ЗАКРЫТАЯ ветка, ждём ~0);
  y_tp   — мета-TP: за 24ч тейк (+2.5R) раньше стопа (−1R) в сторону тренда EMA20-50, {0,1}
           (то, что нужно стратегии);
  y_vol  — будущая вола: перцентиль realized-vol за 24ч (ИЗВЕСТНО-предсказуемо — контроль,
           что скрин ВООБЩЕ способен найти сигнал).

Протокол: train 2021–2024, OOS-1 = 2025, OOS-2 = 2026H1. Дерево depth 3, min_leaf 200.
Метрика: R² (регрессия) / AUC (бинарная), train vs OOS + shuffle-базлайн. Плюс Spearman IC
топ-признаков по годам.

Запуск (контейнер): CUSUM_DATA=<feather> python3 cusum_screen.py
"""
from __future__ import annotations

import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.metrics import roc_auc_score

DATA = os.environ.get("CUSUM_DATA",
                      "/freqtrade/user_data/data/binance/futures/ETH_USDT_USDT-1h-futures.feather")
HS = (1.0, 2.0, 3.0)
H_META, SL_M, TP_M = 24, 1.5, 3.75
PER = {"2024": ("2024-01-01", "2025-01-01"), "2025": ("2025-01-01", "2026-01-01"),
       "2026H1": ("2026-01-01", "2026-07-01")}


def atr_wilder(df, period=14):
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def cusum_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"].to_numpy(float)
    ret = np.zeros(len(c)); ret[1:] = np.diff(np.log(c))
    vol = pd.Series(ret).rolling(72, min_periods=20).std().to_numpy()
    z = np.divide(ret, vol, out=np.zeros_like(ret), where=(vol > 0))
    out = {}
    n = len(z)
    for h in HS:
        spos = np.zeros(n); sneg = np.zeros(n); bars = np.zeros(n); ldir = np.zeros(n)
        ev = np.zeros(n)  # 1 на баре события
        sp = sn = 0.0; bs = 0; ld = 0.0
        for t in range(n):
            sp = max(0.0, sp + z[t]); sn = min(0.0, sn + z[t])
            if sp > h:
                ev[t] = 1; ld = 1.0; bs = 0; sp = 0.0
            elif sn < -h:
                ev[t] = 1; ld = -1.0; bs = 0; sn = 0.0
            else:
                bs += 1
            spos[t], sneg[t], bars[t], ldir[t] = sp, sn, bs, ld
        tag = f"{int(h)}"
        out[f"cusum_spos_{tag}"] = spos
        out[f"cusum_sneg_{tag}"] = sneg
        out[f"cusum_net_{tag}"] = spos + sneg
        out[f"cusum_barssince_{tag}"] = np.log1p(bars)
        out[f"cusum_lastdir_{tag}"] = ldir
        out[f"cusum_events50_{tag}"] = pd.Series(ev).rolling(50, min_periods=10).sum().to_numpy()
    return pd.DataFrame(out, index=df.index)


def build_targets(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"].to_numpy(float); h = df["high"].to_numpy(float); l = df["low"].to_numpy(float)
    atr = atr_wilder(df).to_numpy(float)
    n = len(c)
    ef = df["close"].ewm(span=20, adjust=False).mean().to_numpy()
    es = df["close"].ewm(span=50, adjust=False).mean().to_numpy()
    trend_up = ef > es
    # y_dir: forward-24ч доходность / ATR%
    atr_pct = np.divide(atr, c, out=np.full_like(atr, np.nan), where=(c > 0))
    fwd = np.full(n, np.nan)
    fwd[:-H_META] = (c[H_META:] / c[:-H_META] - 1.0)
    y_dir = np.divide(fwd, atr_pct, out=np.full_like(fwd, np.nan), where=(atr_pct > 0))
    # y_tp: тейк раньше стопа в сторону тренда, {0,1}
    y_tp = np.full(n, np.nan)
    for t in range(n - H_META):
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        hi = h[t + 1:t + H_META + 1]; lo = l[t + 1:t + H_META + 1]
        if trend_up[t]:
            tp = hi >= c[t] + TP_M * a; sl = lo <= c[t] - SL_M * a
        else:
            tp = lo <= c[t] - TP_M * a; sl = hi >= c[t] + SL_M * a
        ti = int(np.argmax(tp)) if tp.any() else H_META + 1
        si = int(np.argmax(sl)) if sl.any() else H_META + 1
        y_tp[t] = 1.0 if ti < si else 0.0
    # y_vol: перцентиль будущей realized-vol за 24ч
    ret = pd.Series(np.log(c)).diff()
    fv = ret.shift(-H_META).rolling(H_META).std()
    y_vol = fv.rolling(500, min_periods=50).rank(pct=True).to_numpy()
    return pd.DataFrame({"y_dir": y_dir, "y_tp": y_tp, "y_vol": y_vol}, index=df.index)


def ic(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 200 or np.unique(x[m]).size < 5:
        return np.nan
    r = spearmanr(x[m], y[m]).correlation
    return float(r) if r is not None else np.nan


def main():
    df = pd.read_feather(DATA); df.index = pd.DatetimeIndex(df["date"])
    print(f"данные {df.index[0]} … {df.index[-1]} n={len(df)}")
    X = cusum_features(df); Y = build_targets(df)
    feats = list(X.columns)

    tr = (X.index >= "2021-01-01") & (X.index < "2025-01-01")
    oos = {"2025": (X.index >= "2025-01-01") & (X.index < "2026-01-01"),
           "2026H1": (X.index >= "2026-01-01") & (X.index < "2026-07-01")}

    print("\n" + "=" * 96)
    print("ДЕРЕВО depth=3: несёт ли группа CUSUM структуру (train 2021-2024 → OOS)")
    print("=" * 96)
    print(f"{'цель':8s} {'тип':5s} {'train':>8s} {'2025':>8s} {'2026H1':>8s} {'shuffle_tr':>11s}  вывод")
    rng = np.random.default_rng(7)
    for col, kind, note in (("y_vol", "R²", "контроль (ждём сигнал)"),
                            ("y_tp", "AUC", "мета-TP (нужно стратегии)"),
                            ("y_dir", "R²", "направление (закрыто, ждём 0)")):
        y = Y[col].to_numpy()
        mtr = tr & np.isfinite(y) & np.isfinite(X).all(axis=1).to_numpy()
        Xtr, ytr = X[mtr].to_numpy(), y[mtr]
        if col == "y_tp":
            mdl = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=0).fit(Xtr, ytr.astype(int))
            sc = lambda m: (roc_auc_score(y[m].astype(int), mdl.predict_proba(X[m].to_numpy())[:, 1])
                            if np.isfinite(y[m]).sum() > 50 and len(np.unique(y[m][np.isfinite(y[m])])) == 2 else np.nan)
            ys = rng.permutation(ytr.astype(int))
            msh = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=0).fit(Xtr, ys)
            sh = roc_auc_score(ytr.astype(int), msh.predict_proba(Xtr)[:, 1])
        else:
            mdl = DecisionTreeRegressor(max_depth=3, min_samples_leaf=200, random_state=0).fit(Xtr, ytr)
            from sklearn.metrics import r2_score
            sc = lambda m: (r2_score(y[m], mdl.predict(X[m].to_numpy())) if np.isfinite(y[m]).sum() > 50 else np.nan)
            ys = rng.permutation(ytr)
            msh = DecisionTreeRegressor(max_depth=3, min_samples_leaf=200, random_state=0).fit(Xtr, ys)
            from sklearn.metrics import r2_score as _r2
            sh = _r2(ytr, msh.predict(Xtr))
        def scm(mask):
            m = mask & np.isfinite(y) & np.isfinite(X).all(axis=1).to_numpy()
            return sc(m)
        s_tr, s25, s26 = sc(mtr), scm(oos["2025"]), scm(oos["2026H1"])
        print(f"{col:8s} {kind:5s} {s_tr:8.3f} {s25:8.3f} {s26:8.3f} {sh:11.3f}  {note}")

    print("\n" + "=" * 96)
    print("Spearman IC топ-признаков CUSUM по годам (|IC| макс на train)")
    print("=" * 96)
    for col in ("y_vol", "y_tp", "y_dir"):
        y = Y[col].to_numpy()
        ics = [(f, ic(X[f].to_numpy()[tr], y[tr])) for f in feats]
        ics = sorted([(f, v) for f, v in ics if np.isfinite(v)], key=lambda kv: -abs(kv[1]))[:5]
        print(f"\n  {col}:")
        for f, v in ics:
            i24 = ic(X[f].to_numpy()[oos_get(X, '2024')], y[oos_get(X, '2024')])
            i25 = ic(X[f].to_numpy()[oos["2025"]], y[oos["2025"]])
            i26 = ic(X[f].to_numpy()[oos["2026H1"]], y[oos["2026H1"]])
            print(f"    {f:22s} IC train {v:+.3f} | 2024 {i24:+.3f} | 2025 {i25:+.3f} | 2026H1 {i26:+.3f}")


def oos_get(X, tag):
    a, b = PER[tag]
    return (X.index >= a) & (X.index < b)


if __name__ == "__main__":
    main()
