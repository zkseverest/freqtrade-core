"""СТАДИЯ A — триаж вариантов сглаженного мульти-траекторного таргета (класс v5_M_T4).
Метрика — DA vs base_rate (НЕ IC: на направленных таргетах IC=магнитуда/vol, доказано разводкой T28).
Для каждого варианта × горизонт-сета: whole-featureset фит (P1 train24→test25, P2 train24+25→test26H1),
  DA_all  = sign(pred) vs sign(эндпоинт fwd-ret на Hmax)  — реализуемое направление;
  DA_conf = то же на топ-трети |pred| (уверенные бары)     — гипотеза meta-labeling;
  base    = max(доля↑, доля↓) = DA «всегда одна сторона»; IC — только диагностика.
Гейт: DA > base+0.04 хотя бы на conf-барах И на обоих периодах → в Стадию B (per-group).

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._smooth_traj_triage
"""
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")
import sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from xgboost import XGBRegressor
from feature_lab.core.pipeline import build_all_groups
from target_lab.core.data import load_feather

sys.path.insert(0, "/home/dev/trade/analytics")
try:
    from signals import c1_ema_any
except Exception:
    c1_ema_any = None

USER = "/home/dev/trade/user-data-ai"; PAIR = "ETH/USDT:USDT"; TR = "20240101-20260630"
# «whole-featureset» для триажа — широкий, но не тотальный (скорость); vol/direction/структура
GROUPS = ["momentum", "volatility", "time_features", "impulse", "levels", "multi_timeframe",
          "returns", "microstructure", "trend", "smart_money", "macd_extended", "prediction_proxy"]

HSETS = {
    "short":    ([4, 8, 12, 16, 20], [0.08, 0.08, 0.10, 0.12, 0.15]),
    "stretched": ([12, 24, 36, 48, 60], [0.10, 0.15, 0.20, 0.25, 0.30]),
}
P1 = (("2024-01-01", "2025-01-01"), ("2025-01-01", "2026-01-01"))
P2 = (("2024-01-01", "2026-01-01"), ("2026-01-01", "2026-07-01"))


def smoothed(df: pd.DataFrame, pts: list[int], clips: list[float]) -> dict[int, pd.Series]:
    """rₖ = mean(close[t+1..t+k]) / close − 1, клип по горизонту (нормировка на ЦЕНУ)."""
    c = df["close"]; out = {}
    for k, cl in zip(pts, clips):
        fut_mean = c.rolling(k).mean().shift(-k)          # среднее будущего окна t+1..t+k
        out[k] = (fut_mean / c - 1.0).clip(-cl, cl)
    return out


def labels(df: pd.DataFrame, pts: list[int], clips: list[float]) -> dict[str, pd.Series]:
    """7 вариантов метки (все — знаковые continuous; фильтр = вес, не маска)."""
    r = smoothed(df, pts, clips); last = pts[-1]; rl = r[last]; n = len(pts)
    stack = pd.concat([r[k] for k in pts], axis=1)
    agree = sum((np.sign(r[k]) == np.sign(rl)).astype(float) for k in pts) / n   # доля согласных знаков
    all_pos = (stack > 0).all(axis=1); all_neg = (stack < 0).all(axis=1)
    hh = np.array(pts, float); hc = hh - hh.mean()
    slope = sum(hc[i] * r[pts[i]] for i in range(n)) / float((hc ** 2).sum())
    L = {}
    L["T7_base"] = rl                                          # репер: длинный сглаж. ретёрн
    L["T4_slope"] = slope                                      # наклон по 5 сглаж. средним
    L["T5_mono"] = rl * agree                                  # мягкое взвешивание согласованностью
    L["T2_k3of5"] = rl * (agree >= 0.6).astype(float)          # жёсткий гейт 3/5 (континуум)
    mono_up = all_pos & (stack.diff(axis=1).iloc[:, 1:] > 0).all(axis=1)
    mono_dn = all_neg & (stack.diff(axis=1).iloc[:, 1:] < 0).all(axis=1)
    L["T1_strong"] = rl * (mono_up | mono_dn).astype(float)    # все 5 в ряд + монотонно
    big = (r[last].abs() >= 0.10)                              # |r_last| ≥ 10% (растянутый = 60h)
    L["T3_bigmove"] = rl * (big & (agree >= 0.6)).astype(float)
    if c1_ema_any is not None:
        mask = c1_ema_any.compute(df).astype(bool)
        L["T6_meta"] = rl.where(mask)                          # только на барах-сетапах (оценка через dropna)
    for k in L:
        L[k] = L[k].copy(); L[k].iloc[-last:] = np.nan
    return L


def fit_da(X: pd.DataFrame, y: pd.Series, fwd_sign: pd.Series, tr, te, hz: int):
    ok = y.notna()
    tri = X.index[((X.index >= tr[0]) & (X.index < tr[1])) & ok]
    if len(tri) > hz: tri = tri[:-hz]
    te_m = (X.index >= te[0]) & (X.index < te[1])
    tei = X.index[te_m & ok & fwd_sign.notna()]
    if len(tri) < 300 or len(tei) < 100: return None
    m = XGBRegressor(n_estimators=200, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                     learning_rate=0.05, tree_method="hist", random_state=42, n_jobs=4, verbosity=0)
    m.fit(X.loc[tri], y.loc[tri]); pred = m.predict(X.loc[tei])
    sf = fwd_sign.loc[tei].values; sp = np.sign(pred)
    ic = spearmanr(pred, y.loc[tei]).correlation
    da_all = float((sp[sp != 0] == sf[sp != 0]).mean())
    thr = np.quantile(np.abs(pred), 2/3)
    cf = np.abs(pred) >= thr
    da_cf = float((sp[cf] == sf[cf]).mean()) if cf.sum() > 30 else float("nan")
    return ic, da_all, da_cf, int(len(tei)), float(cf.mean())


def main():
    df = load_feather(USER, "binance", PAIR, "1h", "futures", TR)
    Xall = {}
    for g in GROUPS:
        raw, _ = build_all_groups(df, [g]); Xall[g] = raw.replace([np.inf, -np.inf], np.nan)
    X = pd.concat(Xall.values(), axis=1)
    print(f"### СТАДИЯ A — триаж сглаж. мульти-траектории. rows={len(df)} features={X.shape[1]} (12 групп)")
    for hs, (pts, clips) in HSETS.items():
        hz = pts[-1]
        fwd = (df["close"].shift(-hz) / df["close"] - 1.0)      # эндпоинт fwd-ret на Hmax — реализуемое направление
        fsign = np.sign(fwd)
        L = labels(df, pts, clips)
        for per_name, (tr, te) in (("P1·25", P1), ("P2·26", P2)):
            up = float((fsign[(df.index >= te[0]) & (df.index < te[1])].dropna() > 0).mean())
            base = max(up, 1 - up)
            print(f"\n── горизонты={hs}{pts} | {per_name} | base_rate(Hmax={hz}h)={base:.3f} "
                  f"| гейт DA>{base+0.04:.3f}")
            print(f"{'вариант':12s}{'IC':>8s}{'DA_all':>9s}{'DA_conf':>9s}{'':>4s}вывод")
            for name, y in L.items():
                r = fit_da(X, y, fsign, tr, te, hz)
                if r is None:
                    print(f"{name:12s}   n/a (мало точек)"); continue
                ic, da_a, da_c, n, cov = r
                best = max(da_a, da_c if da_c == da_c else 0)
                v = "★ бьёт base" if best >= base + 0.04 else ("≈ base" if best >= base - 0.01 else "< base")
                cf = f"{da_c:.3f}" if da_c == da_c else "  —  "
                print(f"{name:12s}{ic:>8.3f}{da_a:>9.3f}{cf:>9s}   {v}")


if __name__ == "__main__":
    main()
