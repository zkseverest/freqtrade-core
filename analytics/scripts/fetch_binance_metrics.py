#!/usr/bin/env python3
"""
Загрузчик внешних данных деривативов Binance (ветка FeatureSources, фаза Ф0).

Качает из бесплатного архива Binance Vision:
  • metrics (daily, 5m): sum_open_interest, long/short ratios, taker ratio;
  • premiumIndexKlines (monthly + daily для текущего месяца, 1h): basis / premium index.

Собирает компактный 1h feather (см. журнал §0.1 / §3.1):
  • metrics: ресемпл 5m→1h = ЗНАЧЕНИЕ ЗАКРЫТОГО ЧАСА (last, НЕ mean) — снапшот на верх часа;
  • premium: close klines, метка = конец часа (момент доступности).
  • колонка `date` = момент ДОСТУПНОСТИ данных, tz-aware UTC, dtype datetime64[ms, UTC]
    (иначе Ошибка #31 при merge_asof). Лаг публикации (§3.1) применяется ниже по стеку — в
    `_enrich_*` стратегии, НЕ здесь.

Хранение (см. s3_external.py):
  • raw 5m без потерь → S3 external/raw/<kind>/  (пересобираемо, VPS-2 его не держит);
  • 1h продукт → локально user-data-ai/data/binance/external/<kind>/ + S3 external/<kind>/.

Инкрементальность: по умолчанию берёт существующее сырьё с S3 и докачивает только
недостающие/неполные дни. `--refresh` — полная перекачка.

Использование:
  python3 analytics/scripts/fetch_binance_metrics.py --symbol ETHUSDT \
      --start 2024-01-01 --end today --kinds metrics,premium
  # флаги: --no-s3 (не заливать в S3), --refresh (полная перекачка), --workers N
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
import socket
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3_external as s3x  # noqa: E402

socket.setdefaulttimeout(40)

VISION = "https://data.binance.vision/data/futures/um"
LOCAL_EXTERNAL = s3x.BASE_DIR / "user-data-ai" / "data" / "binance" / "external"

# Числовые колонки metrics (source-имена — журнал §4 ссылается на них напрямую)
METRICS_NUM_COLS = [
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
]


# ── HTTP ─────────────────────────────────────────────────────────────────────
def _download_zip_csv(url: str) -> Optional[pd.DataFrame]:
    """Качает zip Binance Vision и читает единственный CSV. None при 404/отсутствии."""
    for attempt in range(3):
        try:
            raw = urllib.request.urlopen(url).read()
            z = zipfile.ZipFile(io.BytesIO(raw))
            with z.open(z.namelist()[0]) as fh:
                return pd.read_csv(fh)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt == 2:
                print(f"  WARN HTTP {e.code}: {url}")
                return None
        except Exception as e:  # noqa: BLE001 — сетевые сбои: ретрай, потом пропуск
            if attempt == 2:
                print(f"  WARN {type(e).__name__}: {url}")
                return None
    return None


def _daterange(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def _months(start: date, end: date):
    """Первые числа каждого месяца в [start, end]."""
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield date(y, m, 1)
        m += 1
        if m > 12:
            m, y = 1, y + 1


def _to_utc_ms(s: pd.Series) -> pd.Series:
    """tz-aware UTC → dtype datetime64[ms, UTC] (защита от Ошибки #31)."""
    return pd.to_datetime(s, utc=True).astype("datetime64[ms, UTC]")


# ── METRICS (daily 5m) ───────────────────────────────────────────────────────
def fetch_metrics_raw(symbol: str, start: date, end: date, workers: int,
                      existing: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Качает daily-metrics за диапазон и клеит 5m-DataFrame (инкрементально)."""
    # какие дни уже полны в существующем сырье (288 снапшотов/день)
    full_days: set[date] = set()
    if existing is not None and not existing.empty:
        cnt = existing.groupby(existing["create_time"].dt.date).size()
        full_days = set(cnt[cnt >= 288].index)

    todo = [d for d in _daterange(start, end) if d not in full_days]
    print(f"  metrics: дней в диапазоне={sum(1 for _ in _daterange(start,end))}, "
          f"уже полны={len(full_days)}, качаем={len(todo)}")

    def _one(d: date) -> Optional[pd.DataFrame]:
        url = f"{VISION}/daily/metrics/{symbol}/{symbol}-metrics-{d:%Y-%m-%d}.zip"
        df = _download_zip_csv(url)
        return df

    frames: list[pd.DataFrame] = []
    if existing is not None and not existing.empty:
        frames.append(existing)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, df in enumerate(ex.map(_one, todo)):
            if df is not None and not df.empty:
                frames.append(df)
            if (i + 1) % 100 == 0:
                print(f"    …{i+1}/{len(todo)}")

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    out["create_time"] = _to_utc_ms(out["create_time"])
    out = (out.drop(columns=[c for c in ("symbol",) if c in out.columns])
              .drop_duplicates(subset="create_time", keep="last")
              .sort_values("create_time")
              .reset_index(drop=True))
    for c in METRICS_NUM_COLS:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def assemble_metrics_1h(raw5m: pd.DataFrame) -> pd.DataFrame:
    """5m-снапшоты → 1h: значение закрытого часа (last), метка = верх часа (доступность)."""
    idx = raw5m.set_index("create_time")[METRICS_NUM_COLS]
    # bin (H-1, H] → метка H (label='right'); last = снапшот на HH:00:00
    h = idx.resample("1h", label="right", closed="right").last()
    h = h.reset_index().rename(columns={"create_time": "date"})
    h["date"] = _to_utc_ms(h["date"])
    # Чистка битых снапшотов Binance: OI/OI_value физически не бывают ≤0 → в NaN,
    # чтобы дальше их подхватил единый ffill≤2h на уровне обёрток фич (§4).
    # Коэффициенты (LSR/taker) НЕ трогаем — там значения <1 легитимны.
    for c in ("sum_open_interest", "sum_open_interest_value"):
        h.loc[h[c] <= 0, c] = float("nan")
    return h


# ── PREMIUM (monthly + daily текущего месяца, 1h klines) ─────────────────────
def fetch_premium_1h(symbol: str, start: date, end: date, workers: int) -> pd.DataFrame:
    """Качает premiumIndexKlines (monthly, хвост — daily) и собирает 1h basis."""
    today = datetime.now(timezone.utc).date()
    frames: list[pd.DataFrame] = []

    # полные прошлые месяцы → monthly
    month_urls = []
    for mstart in _months(start, end):
        is_current = (mstart.year, mstart.month) == (today.year, today.month)
        if is_current:
            continue
        month_urls.append(
            f"{VISION}/monthly/premiumIndexKlines/{symbol}/1h/{symbol}-1h-{mstart:%Y-%m}.zip"
        )
    # текущий (неполный) месяц → daily
    day_urls = []
    if (today.year, today.month) >= (start.year, start.month) and \
       (today.year, today.month) <= (end.year, end.month):
        d = date(today.year, today.month, 1)
        while d <= min(end, today):
            day_urls.append(
                f"{VISION}/daily/premiumIndexKlines/{symbol}/1h/{symbol}-1h-{d:%Y-%m-%d}.zip"
            )
            d += timedelta(days=1)

    print(f"  premium: monthly={len(month_urls)}, daily(текущий мес.)={len(day_urls)}")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for df in ex.map(_download_zip_csv, month_urls + day_urls):
            if df is not None and not df.empty:
                frames.append(df)

    if not frames:
        return pd.DataFrame()

    p = pd.concat(frames, ignore_index=True)
    # klines: open_time(ms), open,high,low,close,... — basis = close; доступность = конец часа
    p = p[["open_time", "close"]].copy()
    p["date"] = _to_utc_ms(
        pd.to_datetime(p["open_time"], unit="ms", utc=True) + pd.Timedelta(hours=1)
    )
    p = p.rename(columns={"close": "premium"})[["date", "premium"]]
    p["premium"] = pd.to_numeric(p["premium"], errors="coerce")
    p = (p.drop_duplicates(subset="date", keep="last")
           .sort_values("date").reset_index(drop=True))
    # ограничить диапазоном
    lo = pd.Timestamp(start, tz="UTC"); hi = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    p = p[(p["date"] >= lo) & (p["date"] < hi)].reset_index(drop=True)
    return p


# ── Отчёт ────────────────────────────────────────────────────────────────────
def coverage_report(name: str, df: pd.DataFrame, value_col: str) -> None:
    if df.empty:
        print(f"[{name}] ПУСТО"); return
    d0, d1 = df["date"].min(), df["date"].max()
    expected = int((d1 - d0) / pd.Timedelta(hours=1)) + 1
    got = df["date"].nunique()
    nn = df[value_col].notna().sum()
    print(f"[{name}] {d0} → {d1}")
    print(f"    строк={len(df)} уник.часов={got}/{expected} "
          f"({100*got/expected:.1f}%) non-NaN({value_col})={nn} "
          f"({100*nn/len(df):.1f}%)")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(df.describe().T[["mean", "min", "max"]].to_string())


# ── main ─────────────────────────────────────────────────────────────────────
def process_kind(kind: str, symbol: str, start: date, end: date,
                 workers: int, use_s3: bool, refresh: bool) -> None:
    s3 = s3x.get_client() if use_s3 else None
    local_dir = LOCAL_EXTERNAL / kind
    local_dir.mkdir(parents=True, exist_ok=True)
    assembled_local = local_dir / f"{symbol}-{kind}.feather"

    print(f"\n=== {kind.upper()} {symbol} {start}→{end} ===")

    if kind == "metrics":
        existing = None
        if not refresh and s3 is not None:
            tmp = Path(s3x.BASE_DIR) / "scratch_raw.feather"
            if s3x.download(s3, s3x.raw_key(kind, symbol), tmp):
                existing = pd.read_feather(tmp)
                existing["create_time"] = _to_utc_ms(existing["create_time"])
                print(f"  инкремент: сырьё с S3 {len(existing)} строк "
                      f"(до {existing['create_time'].max()})")
                tmp.unlink(missing_ok=True)
        raw5m = fetch_metrics_raw(symbol, start, end, workers, existing)
        if raw5m.empty:
            print("  НЕТ ДАННЫХ"); return
        assembled = assemble_metrics_1h(raw5m)
        # raw 5m → только S3 (локально не держим)
        if s3 is not None:
            raw_tmp = Path(s3x.BASE_DIR) / f"scratch_{symbol}_raw.feather"
            raw5m.to_feather(raw_tmp)
            s3x.upload(s3, raw_tmp, s3x.raw_key(kind, symbol))
            raw_tmp.unlink(missing_ok=True)
        value_col = "sum_open_interest"

    elif kind == "premium":
        assembled = fetch_premium_1h(symbol, start, end, workers)
        if assembled.empty:
            print("  НЕТ ДАННЫХ"); return
        value_col = "premium"
    else:
        raise ValueError(f"неизвестный kind: {kind}")

    # 1h продукт → локально + S3
    assembled.to_feather(assembled_local)
    print(f"  ✓ локально: {assembled_local}")
    if s3 is not None:
        s3x.upload(s3, assembled_local, s3x.assembled_key(kind, symbol))
    coverage_report(kind, assembled, value_col)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="ETHUSDT")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="today")
    ap.add_argument("--kinds", default="metrics,premium")
    ap.add_argument("--no-s3", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    start = datetime.strptime(a.start, "%Y-%m-%d").date()
    end = (datetime.now(timezone.utc).date() if a.end == "today"
           else datetime.strptime(a.end, "%Y-%m-%d").date())

    for kind in [k.strip() for k in a.kinds.split(",") if k.strip()]:
        process_kind(kind, a.symbol, start, end, a.workers,
                     use_s3=not a.no_s3, refresh=a.refresh)


if __name__ == "__main__":
    main()
