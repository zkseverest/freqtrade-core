"""
Мультиколлинеарность кандидат-групп v17 vs текущий базлайн (БЕЗ Feature Lab).
Индикаторы считаются вручную на pandas/numpy (talib не нужен).

Метод (методология агента 06: per-pair → агрегат):
  для каждой пары строим матрицу [EXISTING + NEW], считаем |Pearson| и VIF,
  затем медиана по парам. NEW-фича помечается DROP, если медиана max|corr|
  с EXISTING >= 0.85 (дублирует занятую ось) или медиана VIF >= 10.

Запуск: /root/analytics_venv/bin/python scripts/multicollinearity_v17.py
"""
import numpy as np
import pandas as pd

BASE = "/root/freqtrade-ai/data/binance/futures"
PAIRS = ["BTC", "ETH", "SOL", "DOGE", "ATOM", "XRP", "XMR", "TON"]  # лидеры + winners + losers
EPS = 1e-9
LN2 = np.log(2.0)


def load(pair, kind):
    return pd.read_feather(f"{BASE}/{pair}_USDT_USDT-1h-{kind}.feather")


def wilder_atr(h, l, c, n=14):
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False).mean()


def wilder_adx(h, l, c, n=14):
    up = h.diff()
    dn = -l.diff()
    plus_dm = (((up > dn) & (up > 0)) * up).fillna(0.0)
    minus_dm = (((dn > up) & (dn > 0)) * dn).fillna(0.0)
    atr = wilder_atr(h, l, c, n)
    pdi = 100 * (plus_dm.ewm(alpha=1.0 / n, adjust=False).mean() / (atr + EPS))
    mdi = 100 * (minus_dm.ewm(alpha=1.0 / n, adjust=False).mean() / (atr + EPS))
    dx = 100 * ((pdi - mdi).abs() / (pdi + mdi + EPS))
    adx = dx.ewm(alpha=1.0 / n, adjust=False).mean()
    return adx, pdi, mdi


def htf_slope(df, rule, span):
    """LOOKAHEAD-SAFE: resample на HTF, ema, slope, shift(1), merge_asof backward."""
    r = (df[["date", "close"]].set_index("date").resample(rule)
         .agg({"close": "last"}).dropna())
    ema = r["close"].ewm(span=span, adjust=False).mean()
    slope = (ema.diff() / (ema + EPS)).shift(1)  # ← shift(1): только закрытый HTF-бар
    s = slope.reset_index().rename(columns={"close": "_slope"})
    s.columns = ["date", "_slope"]
    m = pd.merge_asof(df[["date"]].sort_values("date"), s.sort_values("date"),
                      on="date", direction="backward")
    return m["_slope"].values


def build(pair, btc_close=None, btc_adx=None):
    fut = load(pair, "futures")
    c, h, l = fut["close"], fut["high"], fut["low"]
    ret = c.pct_change()
    atr14 = wilder_atr(h, l, c, 14)
    atr_pct = atr14 / (c + EPS)
    f = pd.DataFrame({"date": fut["date"]})

    # ───── EXISTING (репрезентативный базлайн) ─────
    f["e_atr_pct_14"] = atr_pct
    d = (fut[["date", "high", "low", "close"]].set_index("date").resample("D")
         .agg({"high": "max", "low": "min", "close": "last"}).dropna())
    d_atr = wilder_atr(d["high"], d["low"], d["close"], 14) / (d["close"] + EPS)
    d_atr = d_atr.shift(1).reset_index()                      # shift(1) дневной
    d_atr.columns = ["date", "_d"]
    f["e_1d_atr_pct"] = pd.merge_asof(f[["date"]], d_atr, on="date", direction="backward")["_d"].values
    rv24 = ret.rolling(24).std()
    f["e_sm_vov_72"] = (rv24.rolling(72).std() / (rv24.rolling(72).mean() + EPS))
    f["e_sm_vov_24"] = (atr_pct.rolling(24).std() / (atr_pct.rolling(24).mean() + EPS))
    f["e_sm_skew_168"] = ret.rolling(168).skew()
    f["e_sm_kurt_168"] = ret.rolling(168).kurt()
    f["e_sm_winrate_168"] = (ret > 0).rolling(168).mean()
    f["e_sm_sharpe_24"] = ret.rolling(24).mean() / (ret.rolling(24).std() + EPS) * np.sqrt(24)
    dn = ret.where(ret < 0, 0.0)
    f["e_sm_sortino_24"] = ret.rolling(24).mean() / (dn.rolling(24).std() + EPS) * np.sqrt(24)
    g = ret.where(ret > 0, 0.0).rolling(72).sum()
    p = (-ret.where(ret < 0, 0.0)).rolling(72).sum()
    f["e_sm_gainpain_72"] = g / (p + EPS)
    ema200 = c.ewm(span=200, adjust=False).mean()
    f["e_price_vs_ema200"] = (c - ema200) / (ema200 + EPS)
    ema50 = c.ewm(span=50, adjust=False).mean()
    f["e_ema50_slope"] = ema50.diff() / (ema50 + EPS)
    sma20 = c.rolling(20).mean(); std20 = c.rolling(20).std()
    bw = (4 * std20) / (sma20 + EPS)
    f["e_bb_squeeze"] = bw / (bw.rolling(120, min_periods=30).mean() + EPS)
    f["e_dist_week_high"] = ((h.rolling(168).max() - c) / (c + EPS)).clip(0, 0.5)
    f["e_dist_week_low"] = ((c - l.rolling(168).min()) / (c + EPS)).clip(0, 0.5)

    # ───── G_regime ─────
    adx, pdi, mdi = wilder_adx(h, l, c, 14)
    f["r_adx_14"] = adx / 100.0
    f["r_di_spread"] = (pdi - mdi) / 100.0
    chg = (c - c.shift(24)).abs()
    volpath = c.diff().abs().rolling(24).sum()
    f["r_eff_ratio_24"] = chg / (volpath + EPS)
    f["r_ret_autocorr_24"] = ret.rolling(24).apply(lambda x: pd.Series(x).autocorr(lag=1), raw=False)
    rng = (h - l)
    f["r_range_compress_48"] = rng / (rng.rolling(48).mean() + EPS)

    # ───── G_deriv ─────
    fund = load(pair, "funding_rate")[["date", "open"]].rename(columns={"open": "_fr"})
    fr = pd.merge_asof(f[["date"]].sort_values("date"), fund.sort_values("date"),
                       on="date", direction="backward")["_fr"]
    f["d_funding_now"] = fr.values
    f["d_funding_mean_24"] = fr.rolling(24).mean().values
    f["d_funding_z_72"] = ((fr - fr.rolling(72).mean()) / (fr.rolling(72).std() + EPS)).values
    f["d_funding_cum_24"] = fr.rolling(24).sum().values
    mark = load(pair, "mark")[["date", "close"]].rename(columns={"close": "_mk"})
    mk = pd.merge_asof(fut[["date", "close"]].sort_values("date"), mark.sort_values("date"),
                       on="date", direction="backward")
    f["d_mark_basis"] = ((mk["close"] - mk["_mk"]) / (mk["_mk"] + EPS)).values

    # ───── G_volterm ─────
    f["v_vol_ratio_24_168"] = ret.rolling(24).std() / (ret.rolling(168).std() + EPS)
    f["v_vov_20"] = atr_pct.rolling(20).std() / (atr_pct.rolling(20).mean() + EPS)
    f["v_parkinson_24"] = np.sqrt((np.log((h / (l + EPS)).clip(lower=1e-9)) ** 2).rolling(24).mean() / (4 * LN2))
    f["v_atr_ratio_6_48"] = wilder_atr(h, l, c, 6) / (wilder_atr(h, l, c, 48) + EPS)
    f["v_ret_skew_50"] = ret.rolling(50).skew()

    # ───── G_mtf ─────
    f["m_htf_4h_slope"] = htf_slope(fut, "4h", 20)
    f["m_htf_1d_slope"] = htf_slope(fut, "1D", 20)
    if btc_close is not None:
        btc_ret = btc_close.pct_change()
        bser = pd.DataFrame({"date": load("BTC", "futures")["date"], "_br": btc_ret})
        br = pd.merge_asof(f[["date"]].sort_values("date"), bser.sort_values("date"),
                           on="date", direction="backward")["_br"]
        f["m_rel_str_btc_24"] = (ret.rolling(24).sum().values - br.rolling(24).sum().values)
        ba = pd.DataFrame({"date": load("BTC", "futures")["date"], "_ba": (btc_adx / 100.0).values})
        f["m_btc_adx_14"] = pd.merge_asof(f[["date"]].sort_values("date"), ba.sort_values("date"),
                                          on="date", direction="backward")["_ba"].values
    return f.replace([np.inf, -np.inf], np.nan)


EXIST = lambda cols: [x for x in cols if x.startswith("e_")]
NEWPFX = ("r_", "d_", "v_", "m_")
NEW = lambda cols: [x for x in cols if x.startswith(NEWPFX)]

# BTC опорные ряды для mtf
btc_fut = load("BTC", "futures")
btc_adx, _, _ = wilder_adx(btc_fut["high"], btc_fut["low"], btc_fut["close"], 14)

corr_acc = {}
vif_acc = {}
near_acc = {}
for p in PAIRS:
    f = build(p, btc_close=btc_fut["close"], btc_adx=btc_adx)
    f = f.drop(columns=["date"]).dropna()
    f = f.loc[:, f.std(numeric_only=True) > 1e-12]   # убрать константные (zero-var) для этой пары
    if len(f) < 500:
        print(f"# {p}: мало строк ({len(f)}) — пропуск"); continue
    ex, nw = EXIST(f.columns), NEW(f.columns)
    C = f.corr(method="pearson")
    # max|corr| каждой NEW с любой EXISTING + имя ближайшей
    for n in nw:
        row = C.loc[n, ex].abs()
        mx = row.max()
        if pd.isna(mx):
            continue
        corr_acc.setdefault(n, []).append(mx)
        near_acc.setdefault(n, []).append(row.idxmax())
    # VIF по полной матрице
    allf = ex + nw
    R = f[allf].corr().values
    try:
        vif = np.diag(np.linalg.pinv(R))
    except Exception:
        vif = np.full(len(allf), np.nan)
    for i, name in enumerate(allf):
        if name in nw:
            vif_acc.setdefault(name, []).append(vif[i])

print(f"# Мультиколлинеарность v17 | пар={len(PAIRS)} | порог DROP: max|corr|>=0.85 ИЛИ VIF>=10\n")
print("| NEW фича | группа | медиана max|corr| | ближайшая EXISTING | медиана VIF | вердикт |")
print("|----------|--------|:----:|------|:----:|:----:|")
grp = {"r_": "regime", "d_": "deriv", "v_": "volterm", "m_": "mtf"}
order = sorted(corr_acc, key=lambda x: (x[:2], -np.median(corr_acc[x])))
for n in order:
    mc = float(np.median(corr_acc[n]))
    vf = float(np.nanmedian(vif_acc.get(n, [np.nan])))
    near = pd.Series(near_acc[n]).mode().iloc[0]
    drop = (mc >= 0.85) or (vf >= 10)
    verdict = "❌ DROP" if drop else ("⚠️ watch" if (mc >= 0.7 or vf >= 5) else "✅ keep")
    print("| `%s` | %s | %.2f | `%s` | %.1f | %s |" % (n, grp[n[:2]], mc, near, vf, verdict))
