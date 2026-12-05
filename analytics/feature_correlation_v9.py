"""
Корреляционный анализ признаков FreqAIReturn1m_v9
==================================================
Воспроизводит ВСЕ 39 фичей v9 на реальных данных SOL/USDT:USDT 1m
и строит тепловую карту корреляций.

Запуск:
    python analytics/feature_correlation_v9.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import talib.abstract as ta
from pathlib import Path

DATA_DIR = Path("/data/binance/futures")
OUT_DIR   = Path("/analytics")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Загрузка данных ────────────────────────────────────────────────────────

def load_feather(tf: str) -> pd.DataFrame:
    path = DATA_DIR / f"SOL_USDT_USDT-{tf}-futures.feather"
    df = pd.read_feather(path)
    df.columns = [c.lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date").reset_index(drop=True)
    return df

print("Загружаем данные...")
df1m  = load_feather("1m")
df5m  = load_feather("5m")
df15m = load_feather("15m")

# Обрезаем до 2025-01-01 — 2026-01-01
mask = (df1m["date"] >= "2025-01-01") & (df1m["date"] < "2026-01-01")
df1m = df1m[mask].copy().reset_index(drop=True)
print(f"1m свечей: {len(df1m):,}  ({df1m['date'].iloc[0].date()} – {df1m['date'].iloc[-1].date()})")

# ─── Supertrend (sticky bands) ──────────────────────────────────────────────

def supertrend_dist(df: pd.DataFrame, period: int, mult: float = 3.0) -> pd.Series:
    high  = df["high"].values.astype(float)
    low   = df["low"].values.astype(float)
    close = df["close"].values.astype(float)
    atr   = ta.ATR(df, timeperiod=period).values.astype(float)
    hl2   = (high + low) / 2.0
    upper = hl2 + mult * atr
    lower = hl2 - mult * atr
    n     = len(close)
    direction = np.ones(n)
    for i in range(1, n):
        if np.isnan(atr[i]):
            direction[i] = direction[i - 1]; continue
        if not np.isnan(lower[i - 1]) and lower[i] < lower[i - 1]:
            lower[i] = lower[i - 1]
        if not np.isnan(upper[i - 1]) and upper[i] > upper[i - 1]:
            upper[i] = upper[i - 1]
        if direction[i - 1] == 1:
            direction[i] = 1 if close[i] >= lower[i] else -1
        else:
            direction[i] = -1 if close[i] <= upper[i] else 1
    st_line  = np.where(direction == 1, lower, upper)
    atr_safe = np.where(atr > 0, atr, 1e-9)
    signed   = direction * (close - st_line) / atr_safe
    return pd.Series(signed, index=df.index).clip(-10, 10).fillna(0)

# ─── Вычисление признаков v9 ────────────────────────────────────────────────

def make_features(base: pd.DataFrame, tf_label: str,
                  ref_df: pd.DataFrame = None) -> dict:
    """
    Вычисляет 6 expand_all фичей × 2 периода [15,60] для одного таймфрейма.
    ref_df — базовый 1m датафрейм (для выравнивания по индексу).
    """
    out = {}
    for period in [15, 60]:
        suffix = f"{tf_label}_p{period}"

        adx   = ta.ADX(base, timeperiod=period).rename(f"adx_{suffix}")
        dip   = ta.PLUS_DI(base, timeperiod=period)
        dim   = ta.MINUS_DI(base, timeperiod=period)
        di_d  = (dip - dim).fillna(0).rename(f"di_diff_{suffix}")
        atr   = ta.ATR(base, timeperiod=period)
        atr_p = (atr / (base["close"] + 1e-9)).fillna(0).rename(f"atr_pct_{suffix}")
        ph    = base["high"].rolling(20, min_periods=5).max()
        pl    = base["low"].rolling(20, min_periods=5).min()
        atr_s = atr.ffill().fillna(1e-9)
        ph_d  = ((ph - base["close"]) / atr_s).clip(0, 10).fillna(0).rename(f"pivot_h_{suffix}")
        pl_d  = ((base["close"] - pl) / atr_s).clip(0, 10).fillna(0).rename(f"pivot_l_{suffix}")
        st    = supertrend_dist(base, period).rename(f"supertrend_{suffix}")

        # Ресамплируем на 1m если нужно (forward-fill по времени)
        if ref_df is not None:
            def resample_to_1m(s: pd.Series, name: str) -> np.ndarray:
                """Align lower-TF series to 1m via merge+ffill."""
                tmp = pd.DataFrame({
                    "date": base["date"].dt.tz_localize(None) if base["date"].dt.tz else base["date"],
                    "v": s.values
                })
                ref_dates = ref_df["date"].dt.tz_localize(None) if ref_df["date"].dt.tz else ref_df["date"]
                ref_tmp = pd.DataFrame({"date": ref_dates})
                merged = ref_tmp.merge(tmp, on="date", how="left")
                return merged["v"].ffill().fillna(0).values

            for name, s in [("adx", adx), ("di_diff", di_d), ("atr_pct", atr_p),
                             ("pivot_h", ph_d), ("pivot_l", pl_d), ("supertrend", st)]:
                out[f"{name}_{suffix}"] = resample_to_1m(s, name)
        else:
            for s in [adx, di_d, atr_p, ph_d, pl_d, st]:
                out[s.name] = s.values
    return out

print("Вычисляем признаки 1m...")
feats = {}
feats.update(make_features(df1m, "1m"))

print("Вычисляем признаки 5m (ресамплинг → 1m)...")
df5m_y = df5m[(df5m["date"] >= "2025-01-01") & (df5m["date"] < "2026-01-01")].copy().reset_index(drop=True)
feats.update(make_features(df5m_y, "5m", ref_df=df1m))

print("Вычисляем признаки 15m (ресамплинг → 1m)...")
df15m_y = df15m[(df15m["date"] >= "2025-01-01") & (df15m["date"] < "2026-01-01")].copy().reset_index(drop=True)
feats.update(make_features(df15m_y, "15m", ref_df=df1m))

# standard: hour_sin, hour_cos, vwap_dist
hour = df1m["date"].dt.hour.astype(float)
feats["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
feats["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

tp   = (df1m["high"] + df1m["low"] + df1m["close"]) / 3.0
vol  = df1m["volume"]
vwap = ((tp * vol).rolling(1440, min_periods=60).sum() /
         vol.rolling(1440, min_periods=60).sum().replace(0, np.nan))
atr14 = ta.ATR(df1m, timeperiod=14)
feats["vwap_dist"] = ((df1m["close"] - vwap) / atr14.ffill().fillna(1e-9)).clip(-5, 5).fillna(0).values

# Таргеты (для корреляции с признаками)
n = 60
max_h = df1m["high"].rolling(n).max().shift(-n)
min_l = df1m["low"].rolling(n).min().shift(-n)
feats["TARGET_long_pot"]  = (max_h / df1m["close"] - 1).clip(0, 0.05).fillna(0).values
feats["TARGET_short_pot"] = (df1m["close"] / min_l - 1).clip(0, 0.05).fillna(0).values

print(f"Всего признаков (включая таргеты): {len(feats)}")

# ─── Корреляционная матрица ─────────────────────────────────────────────────

N = len(df1m)
df_feat = pd.DataFrame({k: v[:N] for k, v in feats.items()})
df_feat = df_feat.dropna()

corr = df_feat.corr(method="spearman")   # Spearman — устойчив к выбросам

# Сортируем по кластерам (иерархическая кластеризация)
from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list
from scipy.spatial.distance import squareform

dist  = 1 - corr.abs()
dist  = (dist + dist.T) / 2
np.fill_diagonal(dist.values, 0)
dist  = dist.clip(lower=0)
link  = linkage(squareform(dist.values), method="ward")
order = leaves_list(link)
cols  = corr.columns[order].tolist()
corr_sorted = corr.loc[cols, cols]

# ─── Тепловая карта ─────────────────────────────────────────────────────────

print("Строим тепловую карту...")
n_feat = len(cols)
fig, ax = plt.subplots(figsize=(18, 15))

mask_upper = np.triu(np.ones_like(corr_sorted, dtype=bool), k=1)

sns.heatmap(
    corr_sorted,
    ax=ax,
    mask=mask_upper,
    cmap="RdBu_r",
    center=0,
    vmin=-1, vmax=1,
    linewidths=0.3,
    linecolor="#555",
    annot=(n_feat <= 42),
    fmt=".2f",
    annot_kws={"size": 6},
    cbar_kws={"label": "Spearman ρ", "shrink": 0.7},
)

# Выделяем таргеты (последние строки/столбцы)
target_idx = [i for i, c in enumerate(cols) if c.startswith("TARGET")]
for ti in target_idx:
    ax.add_patch(plt.Rectangle((ti, ti), 1, 1, fill=False,
                                edgecolor="gold", lw=2))

ax.set_title(
    "FreqAIReturn1m v9 — Корреляция признаков (Spearman)\n"
    "SOL/USDT:USDT 1m futures, 2025-01-01 – 2026-01-01",
    fontsize=13, pad=12
)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7)

plt.tight_layout()
out_path = OUT_DIR / "feature_correlation_v9.png"
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nДиаграмма сохранена: {out_path}")
plt.close()

# ─── Высокие корреляции (|r| > 0.7) ────────────────────────────────────────

print("\n" + "="*60)
print("ВЫСОКИЕ КОРРЕЛЯЦИИ (|Spearman ρ| > 0.70):")
print("="*60)

high_corr = []
cols_all = corr_sorted.columns.tolist()
for i, c1 in enumerate(cols_all):
    for j, c2 in enumerate(cols_all):
        if j >= i:
            continue
        r = corr_sorted.loc[c1, c2]
        if abs(r) > 0.70:
            high_corr.append((abs(r), r, c1, c2))

high_corr.sort(reverse=True)
for abs_r, r, c1, c2 in high_corr:
    print(f"  {r:+.3f}  {c1}  ↔  {c2}")

print(f"\nВсего пар с |r| > 0.70: {len(high_corr)}")

# ─── Корреляция с таргетами ────────────────────────────────────────────────

print("\n" + "="*60)
print("КОРРЕЛЯЦИЯ ПРИЗНАКОВ С ТАРГЕТАМИ:")
print("="*60)

feat_cols = [c for c in cols_all if not c.startswith("TARGET")]

for tgt in ["TARGET_long_pot", "TARGET_short_pot"]:
    print(f"\n  {tgt}:")
    tgt_corrs = [(abs(corr_sorted.loc[fc, tgt]), corr_sorted.loc[fc, tgt], fc)
                 for fc in feat_cols]
    tgt_corrs.sort(reverse=True)
    for _, r, fc in tgt_corrs[:10]:
        bar = "█" * int(abs(r) * 20)
        print(f"    {r:+.3f}  {bar:<20}  {fc}")

print("\nГотово!")
