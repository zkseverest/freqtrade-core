"""
PPR × Orderflow — Ф3b: trade-level фичи ВНЕ 30-колоночного каталога (спецификация §5.3 журнала
PPR_Orderflow_MetaLabeling_Research_2026-07.md, пре-регистрирована до прогона).

Сырьё: дневные zip aggTrades (data.binance.vision) ТОЛЬКО за дни с PPR-событиями; день → окна
C1→C2 → 12 фич уровня сделок → сырьё отброшено. Переиспользует fetch_day_zip/read_day_trades/day_url
из scripts/build_orderflow_eventbars.py. События/label/окна — те же, что v2 (§5.1).

Запуск: python3 analytics/target_lab/_ppr_of_v3b_tradelevel.py
Resume: чекпойнт runs/ppr_of_v3b_events_<PAIR>.csv дописывается каждые 25 дней; готовые дни пропускаются.
Выход: runs/ppr_of_v3b_events_<PAIR>_<SIDE>.csv (после полного прогона).
"""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path("/home/dev/trade")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "analytics" / "signals"))

from build_orderflow_eventbars import day_url, fetch_day_zip, read_day_trades  # noqa: E402
from ppr_long import compute as ppr_long  # noqa: E402
from ppr_short import compute as ppr_short  # noqa: E402

OHLCV_DIR = ROOT / "user_data" / "data" / "binance" / "futures"
RUNS = ROOT / "analytics" / "target_lab" / "runs"

PAIRS = ["ETH", "SOL"]
K_ATR, HMAX = 1.0, 24
MIN_TRADES = 50        # валидность: >=50 сделок в C1 и в C2
LOWZONE_FRAC = 0.25
BREAK_WIN_MS = 60_000  # окно «после пробоя» для impulse/ITI
SWEEP_WIN_MS = 5_000   # окно свипа/бёрста
CKPT_EVERY = 25        # дней между чекпойнтами

FEATS = ["tof_break", "break_impulse", "iti_c2_ratio", "iti_break_ratio", "iti_lowzone_ratio",
         "tps_burst", "tps_lowzone_ratio", "iceberg_lowzone", "iceberg_vol_frac",
         "sweep_break", "large_break_frac", "large_lowzone_contra_frac"]


def atr_wilder(df: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False).mean()


def triple_barrier(df: pd.DataFrame, idx: np.ndarray, side: str, atr: pd.Series) -> np.ndarray:
    high, low, close = df["high"].values, df["low"].values, df["close"].values
    out = np.full(len(idx), -1, dtype=int)
    for j, t in enumerate(idx):
        entry, a = close[t], atr.iloc[t]
        if not np.isfinite(a) or a <= 0:
            continue
        tp = entry + K_ATR * a if side == "long" else entry - K_ATR * a
        sl = entry - K_ATR * a if side == "long" else entry + K_ATR * a
        for t2 in range(t + 1, min(t + 1 + HMAX, len(df))):
            hit_tp = high[t2] >= tp if side == "long" else low[t2] <= tp
            hit_sl = low[t2] <= sl if side == "long" else high[t2] >= sl
            if hit_sl:
                out[j] = 0
                break
            if hit_tp:
                out[j] = 1
                break
    return out


def mean_iti(ts: np.ndarray) -> float:
    """Средний межсделочный интервал (мс); NaN если <3 сделок.

    Медиана вырождается в 0 (>50% сделок в одной мс на активном рынке) — среднее устойчиво.
    """
    return float((ts[-1] - ts[0]) / (len(ts) - 1)) if len(ts) >= 3 else np.nan


def max_count_5s(ts: np.ndarray) -> int:
    """Max сделок в скользящем 5с-окне (ts отсортирован)."""
    if len(ts) == 0:
        return 0
    right = np.searchsorted(ts, ts + SWEEP_WIN_MS, side="left")
    return int((right - np.arange(len(ts))).max())


def event_features(tr: pd.DataFrame, c1_open_ms: int, c2_open_ms: int, c2_end_ms: int,
                   c1_low: float, c1_high: float, atr_val: float, side: str) -> dict[str, float]:
    """12 фич §5.3 по сделкам окна события. tr — буфер сделок (ts,price,qty,is_buy), отсортирован."""
    ts_all = tr["ts"].values
    i0, i1, i2 = np.searchsorted(ts_all, [c1_open_ms, c2_open_ms, c2_end_ms])
    w = tr.iloc[i0:i2]
    n1, n2 = i1 - i0, i2 - i1
    if n1 < MIN_TRADES or n2 < MIN_TRADES:
        return {}
    ts, price, qty = w["ts"].values, w["price"].values.astype(float), w["qty"].values.astype(float)
    # агрессия в сторону сделки: long=такер-покупки; short=такер-продажи
    dir_side = w["is_buy"].values if side == "long" else ~w["is_buy"].values
    c1_sl = slice(0, n1)
    c2_sl = slice(n1, n1 + n2)
    dur_w_s = max((ts[-1] - ts[0]) / 1000.0, 1.0)
    base_tps = len(w) / dur_w_s
    rng = max(c1_high - c1_low, 1e-12)

    # зоны (short зеркально)
    if side == "long":
        zone_m = price <= c1_low + LOWZONE_FRAC * rng
        brk_m = (price > c1_high) & (np.arange(len(w)) >= n1)
    else:
        zone_m = price >= c1_high - LOWZONE_FRAC * rng
        brk_m = (price < c1_low) & (np.arange(len(w)) >= n1)

    f: dict[str, float] = {}
    iti_w = mean_iti(ts)

    # --- время/скорость пробоя ---
    if brk_m.any():
        ib = int(np.argmax(brk_m))
        t_brk = ts[ib]
        f["tof_break"] = (t_brk - c2_open_ms) / 3_600_000.0
        in60 = (ts >= t_brk) & (ts < t_brk + BREAK_WIN_MS)
        p_end = price[in60][-1] if in60.any() else price[ib]
        sgn = 1.0 if side == "long" else -1.0
        f["break_impulse"] = sgn * (p_end - price[ib]) / atr_val
        f["iti_break_ratio"] = mean_iti(ts[in60]) / iti_w if iti_w and np.isfinite(iti_w) else np.nan
    else:
        f["tof_break"] = f["break_impulse"] = f["iti_break_ratio"] = np.nan

    # --- межсделочные интервалы / интенсивность ---
    iti_c1, iti_c2 = mean_iti(ts[c1_sl]), mean_iti(ts[c2_sl])
    f["iti_c2_ratio"] = iti_c2 / iti_c1 if iti_c1 and np.isfinite(iti_c1) else np.nan
    f["tps_burst"] = (max_count_5s(ts[c2_sl]) / (SWEEP_WIN_MS / 1000.0)) / base_tps

    zone_ts = ts[zone_m]
    f["iti_lowzone_ratio"] = mean_iti(zone_ts) / iti_w if iti_w and np.isfinite(iti_w) else np.nan
    if len(zone_ts) >= 3:
        zone_secs = len(np.unique(zone_ts // 1000))
        f["tps_lowzone_ratio"] = (len(zone_ts) / max(zone_secs, 1)) / base_tps
    else:
        f["tps_lowzone_ratio"] = np.nan

    # --- айсберг-прокси в зоне: серии контр-агрессорных сделок по одной цене ---
    zc_m = zone_m & ~dir_side  # контр-сторона (long: sell-агрессор у минимума)
    zp = price[zc_m]
    if len(zp) >= 5:
        same = (np.diff(zp) == 0).astype(int)
        run, mx = 1, 1
        for s in same:
            run = run + 1 if s else 1
            mx = max(mx, run)
        f["iceberg_lowzone"] = float(np.log1p(mx))
        prices_u, counts = np.unique(zp, return_counts=True)
        hot = set(prices_u[counts >= 5])
        zq = qty[zc_m]
        zone_qty = qty[zone_m].sum()
        f["iceberg_vol_frac"] = float(zq[np.isin(zp, list(hot))].sum() / zone_qty) if zone_qty > 0 else np.nan
    else:
        f["iceberg_lowzone"] = f["iceberg_vol_frac"] = np.nan

    # --- свип на пробое: max ценовой ход dir-сделок за 5с в break-окне / ATR ---
    bts, bpr = ts[brk_m & dir_side], price[brk_m & dir_side]
    if len(bts) >= 3:
        right = np.searchsorted(bts, bts + SWEEP_WIN_MS, side="left")
        spans = [bpr[i:right[i]].max() - bpr[i:right[i]].min() for i in range(len(bts)) if right[i] - i >= 2]
        f["sweep_break"] = max(spans) / atr_val if spans else np.nan
    else:
        f["sweep_break"] = np.nan

    # --- крупные сделки (p95 по окну события) ---
    p95 = np.percentile(qty, 95)
    bq = qty[brk_m & dir_side]
    f["large_break_frac"] = float(bq[bq > p95].sum() / bq.sum()) if bq.sum() > 0 else np.nan
    zcq = qty[zc_m]
    f["large_lowzone_contra_frac"] = float(zcq[zcq > p95].sum() / zcq.sum()) if zcq.sum() > 0 else np.nan
    return f


def build_pair_events(pair: str) -> pd.DataFrame:
    """Список событий пары (обе стороны): времена окон, уровни C1, ATR, label."""
    ohlcv = pd.read_feather(OHLCV_DIR / f"{pair}_USDT_USDT-1h-futures.feather").sort_values("date").reset_index(drop=True)
    atr = atr_wilder(ohlcv)
    rows = []
    for side, fn in [("long", ppr_long), ("short", ppr_short)]:
        idx = np.where(fn(ohlcv).values)[0]
        idx = idx[(idx >= 1) & (idx + HMAX < len(ohlcv))]
        labels = triple_barrier(ohlcv, idx, side, atr)
        for t, lab in zip(idx, labels):
            c2_open = ohlcv["date"].iloc[t]
            rows.append({
                "pair": pair, "side": side, "date": c2_open, "label": lab,
                "c1_open_ms": int(ohlcv["date"].iloc[t - 1].value // 10**6),
                "c2_open_ms": int(c2_open.value // 10**6),
                "c2_end_ms": int(c2_open.value // 10**6) + 3_600_000,
                "c1_low": float(ohlcv["low"].iloc[t - 1]),
                "c1_high": float(ohlcv["high"].iloc[t - 1]),
                "atr": float(atr.iloc[t]),
            })
    return pd.DataFrame(rows)


def main() -> None:
    RUNS.mkdir(exist_ok=True)
    session = requests.Session()
    for pair in PAIRS:
        ev = build_pair_events(pair)
        # день события = день КОНЦА окна (буфер = хвост пред. дня + текущий день покрывает окно целиком)
        ev["day"] = pd.to_datetime(ev["c2_end_ms"] - 1, unit="ms", utc=True).dt.date
        ckpt = RUNS / f"ppr_of_v3b_ckpt_{pair}.csv"
        done_days: set = set()
        parts = []
        if ckpt.exists():
            prev = pd.read_csv(ckpt, parse_dates=["date"])
            done_days = set(pd.to_datetime(prev["day"]).dt.date)
            parts.append(prev)
            print(f"{pair}: resume, готовых дней {len(done_days)}", flush=True)

        days = sorted(d for d in ev["day"].unique() if d not in done_days)
        print(f"{pair}: событий {len(ev)}, дней к обработке {len(days)}", flush=True)
        prev_tail: pd.DataFrame | None = None
        prev_day: date | None = None
        buf_rows = []
        for k, d in enumerate(days):
            sym = f"{pair}USDT"
            zip_bytes = fetch_day_zip(session, day_url("um", sym, d))
            if zip_bytes is None:
                print(f"{pair} {d}: 404, пропуск", flush=True)
                continue
            tr = read_day_trades(zip_bytes)
            del zip_bytes
            # буфер: хвост (2ч) предыдущего дня, если он СМЕЖНЫЙ, + текущий день
            if prev_tail is not None and prev_day == d - timedelta(days=1):
                buf = pd.concat([prev_tail, tr], ignore_index=True)
            else:
                buf = tr
            day_ev = ev[ev["day"] == d]
            for _, e in day_ev.iterrows():
                f = event_features(buf, e["c1_open_ms"], e["c2_open_ms"], e["c2_end_ms"],
                                   e["c1_low"], e["c1_high"], e["atr"], e["side"])
                row = {"pair": pair, "side": e["side"], "date": e["date"], "day": d, "label": e["label"]}
                row.update({c: f.get(c, np.nan) for c in FEATS})
                buf_rows.append(row)
            cutoff = int(pd.Timestamp(d, tz="UTC").value // 10**6) + 22 * 3_600_000
            prev_tail = tr[tr["ts"] >= cutoff].copy()
            prev_day = d
            del tr, buf
            if (k + 1) % CKPT_EVERY == 0 or k == len(days) - 1:
                parts.append(pd.DataFrame(buf_rows))
                buf_rows = []
                pd.concat(parts, ignore_index=True).to_csv(ckpt, index=False)
                print(f"{pair}: {k + 1}/{len(days)} дней, чекпойнт", flush=True)

        full = pd.concat(parts + ([pd.DataFrame(buf_rows)] if buf_rows else []), ignore_index=True)
        for side in ["long", "short"]:
            sub = full[full["side"] == side].drop(columns=["side", "pair"])
            sub.to_csv(RUNS / f"ppr_of_v3b_events_{pair}_{side}.csv", index=False)
        n_ok = full[FEATS].notna().any(axis=1).sum()
        print(f"{pair}: ГОТОВО, событий с фичами {n_ok}/{len(full)}", flush=True)


if __name__ == "__main__":
    main()
