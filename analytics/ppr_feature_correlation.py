"""
Корреляционный анализ признаков PPRFreqAI
==========================================
Воспроизводит все фичи из PPRFreqAI_v1 на реальных данных BTC/ETH/SOL 4h
и строит тепловую карту + таблицу высококоррелированных пар.

Использует pandas_ta (не talib) — работает напрямую на хосте.

Запуск:
    python3 analytics/ppr_feature_correlation.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pandas_ta as pta
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

DATA_DIR = Path("/home/dev/trade/user_data/data/binance/futures")
OUT_DIR  = Path("/home/dev/trade/analytics")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PAIRS        = ["BTC_USDT_USDT", "ETH_USDT_USDT", "SOL_USDT_USDT"]
PERIOD_START = "2025-01-01"
PERIOD_END   = "2026-01-01"
EPS          = 1e-9


# ─── Загрузка ────────────────────────────────────────────────────────────────

def load_ohlcv(pair: str, tf: str) -> pd.DataFrame:
    path = DATA_DIR / f"{pair}-{tf}-futures.feather"
    df = pd.read_feather(path)
    df.columns = [c.lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df.sort_values("date").reset_index(drop=True)


# ─── SuperTrend (вручную, идентично PPRFreqAI_v1) ────────────────────────────

def calc_supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0):
    atr    = pta.atr(df["high"], df["low"], df["close"], length=period).values
    hl2    = ((df["high"] + df["low"]) / 2.0).values
    upper  = hl2 + mult * atr
    lower  = hl2 - mult * atr
    closes = df["close"].values
    n      = len(closes)
    st     = np.full(n, np.nan)
    dr     = np.zeros(n)
    st[0]  = lower[0] if not np.isnan(lower[0]) else 0.0
    dr[0]  = 1.0
    for i in range(1, n):
        if np.isnan(upper[i]) or np.isnan(lower[i]):
            st[i] = st[i-1]; dr[i] = dr[i-1]; continue
        if dr[i-1] == 1.0:
            cl = max(lower[i], st[i-1]) if not np.isnan(st[i-1]) else lower[i]
            if closes[i] >= cl: st[i] = cl;       dr[i] =  1.0
            else:               st[i] = upper[i]; dr[i] = -1.0
        else:
            cu = min(upper[i], st[i-1]) if not np.isnan(st[i-1]) else upper[i]
            if closes[i] <= cu: st[i] = cu;       dr[i] = -1.0
            else:               st[i] = lower[i]; dr[i] =  1.0
    return pd.Series(st, index=df.index), pd.Series(dr, index=df.index)


# ─── Вычисление признаков (идентично PPRFreqAI_v1) ───────────────────────────

def make_features(df4h: pd.DataFrame, df1d: pd.DataFrame, pair_label: str) -> pd.DataFrame:
    df = df4h.copy()
    c  = df["close"]

    # ── expand_all (periods 10 и 20) ──────────────────────────────────────────
    for p in [10, 20]:
        df[f"rsi_{p}"]      = pta.rsi(c, length=p)
        adx_df              = pta.adx(df["high"], df["low"], c, length=p)
        df[f"adx_{p}"]      = adx_df[f"ADX_{p}"]
        df[f"mfi_{p}"]      = pta.mfi(df["high"], df["low"], c, df["volume"], length=p)
        df[f"mom_{p}"]      = pta.mom(c, length=p)
        df[f"willr_{p}"]    = pta.willr(df["high"], df["low"], c, length=p)
        ema                 = pta.ema(c, length=p)
        df[f"dist_ema_{p}"] = ((c - ema) / (c + EPS)).clip(-0.1, 0.1)
        bb                  = pta.bbands(c, length=p, std=2.0)
        bb_u = bb.filter(like="BBU").iloc[:, 0]
        bb_m = bb.filter(like="BBM").iloc[:, 0]
        bb_l = bb.filter(like="BBL").iloc[:, 0]
        df[f"bb_width_{p}"] = ((bb_u - bb_l) / (bb_m + EPS)).clip(0, 0.5)
        df[f"bb_pos_{p}"]   = ((c - bb_l) / (bb_u - bb_l + EPS)).clip(0.0, 1.0)
        atr_s               = pta.atr(df["high"], df["low"], c, length=p)
        df[f"atr_pct_{p}"]  = (atr_s / (c + EPS)).clip(0, 0.1)

    # ── expand_basic ──────────────────────────────────────────────────────────
    candle_range = df["high"] - df["low"] + EPS
    body = abs(c - df["open"])
    df["close_pct"]     = c.pct_change().clip(-0.5, 0.5)
    df["volume_pct"]    = df["volume"].pct_change().clip(-5.0, 5.0)
    df["body_ratio"]    = (body / candle_range).clip(0, 1)
    df["upper_wick"]    = ((df["high"] - df[["close","open"]].max(axis=1)) / candle_range).clip(0, 1)
    df["lower_wick"]    = ((df[["close","open"]].min(axis=1) - df["low"]) / candle_range).clip(0, 1)
    df["candle_dir"]    = np.where(c > df["open"], 1.0, np.where(c < df["open"], -1.0, 0.0))
    df["hlc3_vs_close"] = (((df["high"] + df["low"] + c) / 3 - c) / (c + EPS)).clip(-0.05, 0.05)

    # ── standard: ВРЕМЯ ───────────────────────────────────────────────────────
    df["day_of_week"]  = df["date"].dt.dayofweek / 6.0
    df["hour_of_day"]  = df["date"].dt.hour / 23.0
    df["day_of_month"] = df["date"].dt.day / 31.0
    df["month"]        = df["date"].dt.month / 12.0
    df["is_weekend"]   = df["date"].dt.dayofweek.isin([5, 6]).astype(float)

    # ── standard: PPR структура (3 свечи) ────────────────────────────────────
    for shift, prefix in [(1, "c2"), (2, "c1")]:
        h = df["high"].shift(shift); l = df["low"].shift(shift)
        o = df["open"].shift(shift); cl = df["close"].shift(shift)
        r = h - l + EPS; bd = abs(cl - o)
        df[f"ppr_{prefix}_body"]  = (bd / r).clip(0, 1)
        df[f"ppr_{prefix}_uwick"] = ((h - pd.concat([cl,o],axis=1).max(axis=1)) / r).clip(0, 1)
        df[f"ppr_{prefix}_lwick"] = ((pd.concat([cl,o],axis=1).min(axis=1) - l) / r).clip(0, 1)
        df[f"ppr_{prefix}_dir"]   = np.where(cl > o, 1.0, -1.0)
        df[f"ppr_{prefix}_size"]  = (r / (df["high"] - df["low"] + EPS)).clip(0, 5)
    df["ppr_c1_vs_c0"] = ((df["high"].shift(1) - df["low"].shift(1) + EPS) / candle_range).clip(0, 5)
    df["ppr_c2_vs_c1"] = ((df["high"].shift(2) - df["low"].shift(2) + EPS) /
                           (df["high"].shift(1) - df["low"].shift(1) + EPS)).clip(0, 5)

    # ── standard: VWAP + ОБЪЁМ ────────────────────────────────────────────────
    tp    = (df["high"] + df["low"] + c) / 3.0
    vwap  = (tp * df["volume"]).rolling(20, min_periods=5).sum() / (df["volume"].rolling(20, min_periods=5).sum() + EPS)
    df["dist_vwap"]    = ((c - vwap) / (c + EPS)).clip(-0.2, 0.2)
    vol20 = df["volume"].rolling(20, min_periods=5).mean() + EPS
    vol50 = df["volume"].rolling(50, min_periods=10).mean() + EPS
    df["vol_spike"]    = (df["volume"] / vol20).clip(0, 10)
    df["vol_ma_ratio"] = (vol20 / vol50).clip(0, 5)
    df["vol_trend"]    = (df["volume"].rolling(5, min_periods=2).mean() / vol20).clip(0, 5)

    # ── standard: ИШИМОКУ ────────────────────────────────────────────────────
    tenkan = (df["high"].rolling(9).max() + df["low"].rolling(9).min()) / 2.0
    kijun  = (df["high"].rolling(26).max() + df["low"].rolling(26).min()) / 2.0
    s_a    = ((tenkan + kijun) / 2.0).shift(26)
    s_b    = ((df["high"].rolling(52).max() + df["low"].rolling(52).min()) / 2.0).shift(26)
    df["ichi_tk_diff"]   = ((tenkan - kijun) / (c + EPS)).clip(-0.1, 0.1)
    df["dist_tenkan"]    = ((c - tenkan) / (c + EPS)).clip(-0.1, 0.1)
    df["dist_kijun"]     = ((c - kijun) / (c + EPS)).clip(-0.1, 0.1)
    cloud_top = pd.concat([s_a, s_b], axis=1).max(axis=1)
    cloud_bot = pd.concat([s_a, s_b], axis=1).min(axis=1)
    df["dist_cloud_top"] = ((c - cloud_top) / (c + EPS)).clip(-0.1, 0.1)
    df["dist_cloud_bot"] = ((c - cloud_bot) / (c + EPS)).clip(-0.1, 0.1)
    df["cloud_position"] = np.where(c > cloud_top, 1.0, np.where(c < cloud_bot, -1.0, 0.0))

    # ── standard: KELTNER ────────────────────────────────────────────────────
    kc_ema = pta.ema(c, length=20)
    kc_atr = pta.atr(df["high"], df["low"], c, length=20)
    kc_u   = kc_ema + 2.0 * kc_atr
    kc_l   = kc_ema - 2.0 * kc_atr
    kc_w   = kc_u - kc_l + EPS
    df["kc_position"]    = ((c - kc_l) / kc_w).clip(0, 1)
    df["dist_kc_upper"]  = ((c - kc_u) / (c + EPS)).clip(-0.1, 0.1)
    df["dist_kc_lower"]  = ((c - kc_l) / (c + EPS)).clip(-0.1, 0.1)
    df["kc_width_pct"]   = (kc_w / (c + EPS)).clip(0, 0.2)

    # ── standard: SUPERTREND ─────────────────────────────────────────────────
    st_line, st_dir = calc_supertrend(df, period=10, mult=3.0)
    df["st_dir"]          = st_dir
    df["dist_supertrend"] = ((c - st_line) / (c + EPS)).clip(-0.15, 0.15)

    # ── standard: ФРАКТАЛЫ ───────────────────────────────────────────────────
    r5_max = df["high"].rolling(5, min_periods=5).max()
    r5_min = df["low"].rolling(5, min_periods=5).min()
    frac_h = (df["high"].shift(2) == r5_max.shift(2)).astype(float)
    frac_l = (df["low"].shift(2) == r5_min.shift(2)).astype(float)
    df["fractal_high"]   = frac_h
    df["fractal_low"]    = frac_l
    df["dist_frac_high"] = ((c - df["high"].where(frac_h==1).ffill()) / (c + EPS)).clip(-0.2, 0.2)
    df["dist_frac_low"]  = ((c - df["low"].where(frac_l==1).ffill()) / (c + EPS)).clip(-0.2, 0.2)
    df["dist_20h_max"]   = ((c - df["high"].rolling(20, min_periods=5).max()) / (c + EPS)).clip(-0.2, 0.0)
    df["dist_20h_min"]   = ((c - df["low"].rolling(20, min_periods=5).min()) / (c + EPS)).clip(0.0, 0.2)

    # ── standard: 1D КОНТЕКСТ ────────────────────────────────────────────────
    if not df1d.empty:
        d = df1d.copy()
        d_ema20 = pta.ema(d["close"], length=20)
        d_ema50 = pta.ema(d["close"], length=50)
        d_rsi   = pta.rsi(d["close"], length=14)
        d_adx_  = pta.adx(d["high"], d["low"], d["close"], length=14)
        d_atr_  = pta.atr(d["high"], d["low"], d["close"], length=14)
        d["d_ema_slope"]  = ((d_ema20 - d_ema20.shift(5)) / (d_ema20.shift(5) + EPS)).clip(-0.1, 0.1)
        d["d_rsi"]        = d_rsi / 100.0
        d["d_adx"]        = d_adx_["ADX_14"] / 100.0
        d["d_atr_pct"]    = (d_atr_ / (d["close"] + EPS)).clip(0, 0.2)
        d["d_trend"]      = np.where(d["close"] > d_ema20,
                                     np.where(d["close"] > d_ema50, 1.0, 0.5), 0.0)
        d["d_ema_cross"]  = ((d_ema20 - d_ema50) / (d["close"] + EPS)).clip(-0.1, 0.1)
        cols1d = ["date","d_ema_slope","d_rsi","d_adx","d_atr_pct","d_trend","d_ema_cross"]
        df = pd.merge_asof(df.sort_values("date"), d[cols1d].sort_values("date"),
                           on="date", direction="backward")
        df = df.sort_values("date").reset_index(drop=True)
        for col in cols1d[1:]:
            df[col] = df[col].fillna(0.0)

    # ── ТАРГЕТЫ ───────────────────────────────────────────────────────────────
    n = 10  # label_period_candles
    df["TARGET_ret"] = (c.shift(-n).rolling(n).mean() / (c + EPS) - 1).clip(-0.15, 0.15)

    # TP/SL first-hit (упрощённый)
    rr, sl_off = 2.0, 0.001
    H = df["high"].values; L = df["low"].values
    PH = df["high"].shift(1).values; PL = df["low"].shift(1).values
    tp_long = np.zeros(len(df), dtype=np.float32)
    tp_short = np.zeros(len(df), dtype=np.float32)
    for i in range(len(df) - n):
        ph, pl = PH[i], PL[i]
        if np.isnan(ph) or np.isnan(pl): continue
        el = ph; sl = pl * (1 - sl_off); risk = el - sl
        if risk > 0:
            tp = el + risk * rr
            fh = H[i+1:i+n+1]; fl = L[i+1:i+n+1]
            tph = np.where(fh >= tp)[0]; slh = np.where(fl <= sl)[0]
            if len(tph): tp_long[i] = 1.0 if (not len(slh) or tph[0] < slh[0]) else 0.0
        es = pl; ss = ph * (1 + sl_off); rsk = ss - es
        if rsk > 0:
            ts = es - rsk * rr
            fh2 = H[i+1:i+n+1]; fl2 = L[i+1:i+n+1]
            tps = np.where(fl2 <= ts)[0]; sls = np.where(fh2 >= ss)[0]
            if len(tps): tp_short[i] = 1.0 if (not len(sls) or tps[0] < sls[0]) else 0.0
    df["TARGET_tp_long"]  = tp_long
    df["TARGET_tp_short"] = tp_short
    df["_pair"] = pair_label
    return df


# ─── MAIN ────────────────────────────────────────────────────────────────────

print("Загружаем данные...")
frames = []
for pair in PAIRS:
    df4h = load_ohlcv(pair, "4h")
    df1d = load_ohlcv(pair, "1d")
    mask = (df4h["date"] >= PERIOD_START) & (df4h["date"] < PERIOD_END)
    df4h_y = df4h[mask].copy().reset_index(drop=True)
    df1d_y = df1d[df1d["date"] < PERIOD_END].copy().reset_index(drop=True)
    print(f"  {pair}: 4h={len(df4h_y)}, 1d={len(df1d_y)}")
    frames.append(make_features(df4h_y, df1d_y, pair.split("_")[0]))

df_all = pd.concat(frames, ignore_index=True)

skip = {"date","open","high","low","close","volume","_pair"}
feat_cols   = [c for c in df_all.columns if c not in skip and not c.startswith("TARGET")]
target_cols = [c for c in df_all.columns if c.startswith("TARGET")]
df_feat = df_all[feat_cols + target_cols].dropna()
print(f"\nВсего строк: {len(df_feat):,} | Признаков: {len(feat_cols)} | Таргетов: {len(target_cols)}")

# ─── Корреляция ───────────────────────────────────────────────────────────────
print("Вычисляем корреляцию (Spearman)...")
corr = df_feat.corr(method="spearman")

# Кластеризация для сортировки
feat_only = [c for c in corr.columns if not c.startswith("TARGET")]
corr_f = corr.loc[feat_only, feat_only]
dist = (1 - corr_f.abs())
dist = ((dist + dist.T) / 2).clip(lower=0)
dist_arr = dist.values.copy()
np.fill_diagonal(dist_arr, 0.0)
order = leaves_list(linkage(squareform(dist_arr), method="ward"))
sf = [feat_only[i] for i in order]

# ─── Тепловая карта ───────────────────────────────────────────────────────────
print("Строим тепловую карту...")
corr_s = corr_f.loc[sf, sf]
nf = len(sf)
cell = max(0.2, 14.0 / nf)
fig, ax = plt.subplots(figsize=(nf*cell + 2, nf*cell + 1.5))
sns.heatmap(corr_s, ax=ax, mask=np.triu(np.ones_like(corr_s, dtype=bool), k=1),
            cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            linewidths=0.2, linecolor="#666",
            annot=(nf <= 55), fmt=".2f", annot_kws={"size": 5},
            cbar_kws={"label": "Spearman ρ", "shrink": 0.6})
ax.set_title(
    f"PPRFreqAI — Корреляция признаков (Spearman)\n"
    f"BTC/ETH/SOL 4h | {PERIOD_START}–{PERIOD_END} | {len(df_feat):,} строк",
    fontsize=11, pad=10)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=6)
ax.set_yticklabels(ax.get_yticklabels(), fontsize=6)
plt.tight_layout()
heatmap_path = OUT_DIR / "ppr_feature_correlation.png"
fig.savefig(heatmap_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Тепловая карта сохранена: {heatmap_path}")

# ─── Высокие корреляции ───────────────────────────────────────────────────────
print("\n" + "="*70)
print("ВЫСОКИЕ КОРРЕЛЯЦИИ (|ρ| > 0.80) — кандидаты на удаление:")
print("="*70)
high_corr = []
for i, c1 in enumerate(sf):
    for j, c2 in enumerate(sf):
        if j >= i: continue
        r = corr_s.loc[c1, c2]
        if abs(r) > 0.80:
            high_corr.append((abs(r), r, c1, c2))
high_corr.sort(reverse=True)
for ar, r, c1, c2 in high_corr:
    print(f"  {r:+.3f}  {c1:<38} ↔  {c2}")
print(f"\nПар с |ρ| > 0.80: {len(high_corr)}")

# ─── Корреляция с таргетами ───────────────────────────────────────────────────
print("\n" + "="*70)
print("ТОП-20 ПРИЗНАКОВ ПО КОРРЕЛЯЦИИ С ТАРГЕТАМИ:")
print("="*70)
for tgt in target_cols:
    tgt_c = [(abs(corr.loc[f, tgt]), corr.loc[f, tgt], f) for f in feat_only]
    tgt_c.sort(reverse=True)
    print(f"\n  {tgt}:")
    for _, r, f in tgt_c[:20]:
        print(f"    {r:+.3f}  {'█'*int(abs(r)*30):<30}  {f}")

# ─── Рекомендации к удалению ─────────────────────────────────────────────────
print("\n" + "="*70)
print("РЕКОМЕНДАЦИИ К УДАЛЕНИЮ:")
print("(высокая корреляция с другим признаком + низкая с таргетом)")
print("="*70)
tgt_mean = {f: np.mean([abs(corr.loc[f, t]) for t in target_cols]) for f in feat_only}
candidates = {}
for _, _, c1, c2 in high_corr:
    drop = c1 if tgt_mean[c1] <= tgt_mean[c2] else c2
    keep = c2 if drop == c1 else c1
    if drop not in candidates:
        candidates[drop] = keep
for drop, keep in sorted(candidates.items(), key=lambda x: tgt_mean[x[0]]):
    print(f"  УБРАТЬ {drop:<40} (r_tgt={tgt_mean[drop]:.3f}) → ОСТАВИТЬ {keep}")

# ─── CSV ──────────────────────────────────────────────────────────────────────
csv_path = OUT_DIR / "ppr_feature_correlation.csv"
corr.loc[sf + target_cols, sf + target_cols].to_csv(csv_path)
print(f"\nПолная матрица → {csv_path}")
print("Готово!")
