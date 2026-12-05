"""
Прямой тест lookahead для %-4h_trend и %-1d_atr_pct.

Симулирует merge_asof(direction=backward) как в коде стратегии,
и сравнивает с корректным (shifted) вариантом.

Если current_approach vs shifted_approach расходятся → lookahead есть.
Если они совпадают → dp в backtesting уже делает правильный сдвиг.
"""
import pandas as pd
import numpy as np
import talib.abstract as ta

DATA_DIR = "/freqtrade/user_data/data/binance/futures"
PAIR = "ETH_USDT_USDT"

# Загружаем 1h и 4h данные
df_1h = pd.read_feather(f"{DATA_DIR}/{PAIR}-1h-futures.feather")
df_4h = pd.read_feather(f"{DATA_DIR}/{PAIR}-4h-futures.feather")

# Стандартизируем колонки
df_1h = df_1h.rename(columns=str.lower) if "Open" in df_1h.columns else df_1h
df_4h = df_4h.rename(columns=str.lower) if "Open" in df_4h.columns else df_4h

# Нормализуем datetime
df_1h["date"] = pd.to_datetime(df_1h["date"], utc=True).dt.as_unit("ms")
df_4h["date"] = pd.to_datetime(df_4h["date"], utc=True).dt.as_unit("ms")

df_1h = df_1h.sort_values("date").reset_index(drop=True)
df_4h = df_4h.sort_values("date").reset_index(drop=True)

# Ограничиваем диапазон
mask_1h = (df_1h["date"] >= "2025-01-01") & (df_1h["date"] < "2026-01-01")
mask_4h = (df_4h["date"] >= "2024-07-01") & (df_4h["date"] < "2026-01-05")
df_1h = df_1h[mask_1h].copy()
df_4h = df_4h[mask_4h].copy()

print(f"1h bars: {len(df_1h)}, 4h bars: {len(df_4h)}")

# Вычисляем %-4h_trend для 4h данных
eps = 1e-9
ema20_4h = ta.EMA(df_4h, timeperiod=20)
ema50_4h = ta.EMA(df_4h, timeperiod=50)
df_4h["pct_4h_trend"] = np.where(
    df_4h["close"] > ema20_4h,
    np.where(df_4h["close"] > ema50_4h, 1.0, 0.5),
    0.0,
)

# ── ВАРИАНТ A: как в коде стратегии (dp.get_pair_dataframe) ─────────────────
# dp в backtesting возвращает 4h bars где date < current_1h_date + 4h
# Но merge_asof backward: для 1h bar T → последний 4h bar с date ≤ T
# Вопрос: включает ли dp 4h bar с date=T_4h_open даже если T < T_4h_close?

# Симулируем: merge_asof backward (всё что доступно по дате)
df_merged_A = pd.merge_asof(
    df_1h.sort_values("date"),
    df_4h[["date", "pct_4h_trend"]].rename(columns={"pct_4h_trend": "trend_A"}).sort_values("date"),
    on="date",
    direction="backward",
)

# ── ВАРИАНТ B: корректный — 4h bar ДОЛЖЕН быть уже ЗАКРЫТ к моменту 1h bar ──
# 4h bar закрывается в date + 4h. Значит для 1h bar T,
# корректный 4h bar = последний 4h bar чья date+4h ≤ T
# Иными словами: сдвигаем 4h bars на 1 период (shift)
df_4h_shifted = df_4h.copy()
df_4h_shifted["date_closed"] = (df_4h_shifted["date"] + pd.Timedelta(hours=4)).dt.as_unit("ms")
df_4h_shifted = df_4h_shifted.rename(columns={"pct_4h_trend": "trend_B"})

df_merged_B = pd.merge_asof(
    df_1h.sort_values("date"),
    df_4h_shifted[["date_closed", "trend_B"]].rename(columns={"date_closed": "date"}).sort_values("date"),
    on="date",
    direction="backward",
)

# ── СРАВНЕНИЕ ─────────────────────────────────────────────────────────────────
df_cmp = df_merged_A[["date", "close", "trend_A"]].copy()
df_cmp["trend_B"] = df_merged_B["trend_B"].values
df_cmp["differs"] = df_cmp["trend_A"] != df_cmp["trend_B"]

print(f"\nРасхождения trend_A vs trend_B: {df_cmp['differs'].sum()} из {len(df_cmp)} баров")
print(f"Процент расхождений: {df_cmp['differs'].mean()*100:.2f}%")

# Когда именно расходятся?
diff_rows = df_cmp[df_cmp["differs"]].head(20)
print("\nПример расхождений:")
print(diff_rows[["date", "trend_A", "trend_B"]].to_string())

print("\n" + "="*60)
# ── ТЕСТ 1d_atr_pct ──────────────────────────────────────────────────────────
df_1d = pd.read_feather(f"{DATA_DIR}/{PAIR}-1d-futures.feather")
df_1d["date"] = pd.to_datetime(df_1d["date"], utc=True).dt.as_unit("ms")
df_1d = df_1d.sort_values("date")
mask_1d = (df_1d["date"] >= "2024-07-01") & (df_1d["date"] < "2026-01-05")
df_1d = df_1d[mask_1d].copy()

df_1d["atr14"] = ta.ATR(df_1d, timeperiod=14)
df_1d["pct_1d_atr"] = (df_1d["atr14"] / (df_1d["close"] + eps)).clip(0.0, 0.15)

# Вариант A: без сдвига (как в коде — resample без shift)
merged_1d_A = pd.merge_asof(
    df_1h.sort_values("date"),
    df_1d[["date", "pct_1d_atr"]].rename(columns={"pct_1d_atr": "atr_A"}).sort_values("date"),
    on="date", direction="backward",
)
# Вариант B: со сдвигом (вчерашний день)
df_1d_shifted = df_1d.copy()
df_1d_shifted["date_closed"] = (df_1d_shifted["date"] + pd.Timedelta(days=1)).dt.as_unit("ms")
merged_1d_B = pd.merge_asof(
    df_1h.sort_values("date"),
    df_1d_shifted[["date_closed", "pct_1d_atr"]].rename(
        columns={"date_closed": "date", "pct_1d_atr": "atr_B"}).sort_values("date"),
    on="date", direction="backward",
)

atr_A = merged_1d_A["atr_A"].fillna(0)
atr_B = merged_1d_B["atr_B"].fillna(0)
diff_atr = (atr_A - atr_B).abs()
print(f"%-1d_atr_pct расхождение A vs B:")
print(f"  Mean abs diff: {diff_atr.mean():.6f}")
print(f"  Max abs diff:  {diff_atr.max():.6f}")
print(f"  Bars where diff>0.001: {(diff_atr > 0.001).sum()} ({(diff_atr > 0.001).mean()*100:.1f}%)")
print(f"\n  A sample mean: {atr_A.mean():.6f}")
print(f"  B sample mean: {atr_B.mean():.6f}")
print(f"  Corr(A, B): {atr_A.corr(atr_B):.4f}")
print(f"\n→ Если corr≈1 и diff≈0 → нет lookahead (A=B в backtesting)")
print(f"→ Если diff>0 → B правильнее (сдвинутый вариант)")
