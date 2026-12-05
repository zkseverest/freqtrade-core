"""
Батч Feature Lab F03 — Extrema: 31 пара, order=8, time_stop=24h.
order8_ts24 — лучший вариант для популяции (9/36 MODEL_LAB в Target Lab).

Запуск (последовательно, как раньше):
    cd /home/dev/trade/analytics
    python3 batch_run_fl_extrema.py

Запуск с параллелизмом по парам (VPS-2, 24 vCPU / 15Gi RAM — RAM-bound):
    cd /home/dev/trade/analytics
    FL_N_JOBS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        python3 batch_run_fl_extrema.py --workers 6 --threads-per-worker 4

При 15Gi RAM безопасно ≤6 воркеров (каждый грузит df пары + строит ~226 raw-фич, пик ~1.5-2Gi).
6 воркеров × 4 потока = 24 ядра без oversubscription. При available<2Gi → снизить до --workers 4.
"""
import argparse
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

# ─── Конфигурация ────────────────────────────────────────────────────────────

ALL_PAIRS = [
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "BNB/USDT:USDT",
    "DOGE/USDT:USDT",
    "AAVE/USDT:USDT",
    "ADA/USDT:USDT",
    "IOTA/USDT:USDT",
    "ZEC/USDT:USDT",
    "FIL/USDT:USDT",
    "TON/USDT:USDT",
    "QTUM/USDT:USDT",
    "1INCH/USDT:USDT",
    "EGLD/USDT:USDT",
    "BAND/USDT:USDT",
    "ATOM/USDT:USDT",
    "BCH/USDT:USDT",
    "TAO/USDT:USDT",
    "OP/USDT:USDT",
    "XRP/USDT:USDT",
    "DOT/USDT:USDT",
    "SOL/USDT:USDT",
    "1000SHIB/USDT:USDT",
    "NEAR/USDT:USDT",
    "SUI/USDT:USDT",
    "SUSHI/USDT:USDT",
    "HBAR/USDT:USDT",
    "AVAX/USDT:USDT",
    "XMR/USDT:USDT",
    "LINK/USDT:USDT",
    "ARPA/USDT:USDT",
    "LTC/USDT:USDT",
]

TARGET_MODULE = "extrema_smoothed"
# order=12 ts=24: выбран в Phase 0 (2026-05-26) — 6 MODEL_LAB-пар, лучшая
# стабильность (σ=1.64), IC=0.391, TP=0.82. Крупные свинги, чище мелкого order=8.
TARGET_PARAMS = {"order": 12, "time_stop_h": 24}

USERDATA_DIR = "/home/dev/trade/user-data-ai"
EXCHANGE = "binance"
TIMEFRAME = "1h"
CANDLE_TYPE = "futures"
TIMERANGE = "20250101-20260101"

# Спот-объём для группы volume (vol_spot_* / perp_spot_* фичи). Спот-данные
# лежат в обычном (не FreqAI) userdata, candle_type="spot". None → спот пропущен.
# На VPS-2 путь другой — скорректировать перед запуском. Если данных нет —
# load_feather бросит FileNotFoundError, спот-фичи тихо пропускаются (как в cli.py).
SPOT_USERDATA_DIR = "/home/dev/trade/user_data"

# swing_position — ключевая группа для extrema (reference_feature таргета)
GROUPS = [
    "swing_position",
    "levels",          # НОВОЕ: PDH/PWH/PMH, round, фракталы, rolling H/L (dist/inzone/cross)
    "momentum",
    "trend",
    "volatility",
    "volume",
    "time_features",
    "microstructure",
    "regime",
    "returns",
]

SEL_CFG = {
    "max_nan_ratio": 0.3,
    "corr_threshold": 0.90,
    "mi_top_n": 40,
    "perm_repeats": 5,
    "perm_splits": 3,
    "perm_min_samples": 300,
    "final_top_n": 20,
    "compute_vif": False,
    "vif_filter": False,
}


# ─── Обработка одной пары (воркер) ──────────────────────────────────────────────


def run_pair(pair: str) -> tuple[str, list[dict], str]:
    """
    Полный цикл Feature Lab для одной пары: load → target → features → selection.

    Возвращает (ticker, records, status_msg). records — список dict с фичами для
    агрегации (пустой при skip). Тяжёлые импорты делаются здесь (ленивая загрузка),
    чтобы воркеры читали FL_N_JOBS/OMP_NUM_THREADS из env, выставленного в main()
    ДО создания пула (selection.py читает FL_N_JOBS на этапе импорта модуля).
    """
    import importlib

    from target_lab.core.data import load_feather
    from feature_lab.core.pipeline import build_all_groups, run_selection
    from signals import resolve_mask

    ticker = pair.split("/")[0]

    try:
        df = load_feather(
            userdata_dir=USERDATA_DIR,
            exchange=EXCHANGE,
            pair=pair,
            timeframe=TIMEFRAME,
            candle_type=CANDLE_TYPE,
            timerange=TIMERANGE,
        )
    except Exception as e:
        return ticker, [], f"SKIP (load error): {e}"

    if df.empty:
        return ticker, [], "SKIP (empty df)"

    # Опционально подмешиваем спот-объём+OHLC (для vol_spot_*/perp_spot_* фич
    # группы volume). Логика идентична feature_lab/cli.py:66-84.
    spot_note = ""
    if SPOT_USERDATA_DIR:
        spot_pair = pair.split(":")[0]  # "BTC/USDT:USDT" → "BTC/USDT"
        try:
            spot_df = load_feather(
                userdata_dir=SPOT_USERDATA_DIR,
                exchange=EXCHANGE,
                pair=spot_pair,
                timeframe=TIMEFRAME,
                candle_type="spot",
                timerange=TIMERANGE,
            )
            df["vol_spot"] = spot_df["volume"].reindex(df.index)
            for col in ("high", "low", "close"):
                df[f"{col}_spot"] = spot_df[col].reindex(df.index)
            spot_note = f" spot={df['vol_spot'].notna().sum()}/{len(df)}"
        except FileNotFoundError:
            spot_note = " spot=нет"

    # Таргет
    try:
        tmod = importlib.import_module(f"target_lab.targets.{TARGET_MODULE}")
        target = tmod.compute(df, **TARGET_PARAMS)
    except Exception as e:
        return ticker, [], f"SKIP (target error): {e}"

    # always_on маска — все бары (нет паттерна)
    mask = resolve_mask("always_on", df)
    common_idx = df.index.intersection(target.dropna().index).intersection(mask.index[mask])

    if len(common_idx) < SEL_CFG["perm_min_samples"]:
        return ticker, [], f"SKIP: только {len(common_idx)} баров (мин {SEL_CFG['perm_min_samples']})"

    # Строим фичи
    try:
        raw, _ = build_all_groups(df, GROUPS)
    except Exception as e:
        return ticker, [], f"SKIP (features error): {e}"

    X = raw.loc[common_idx]
    y = target.loc[common_idx]
    n_bars = len(X)

    try:
        stages = run_selection(X, y, SEL_CFG)
    except Exception as e:
        return ticker, [], f"SKIP (selection error): {e}"

    perm = stages.get("perm_scores", {})
    final = stages.get("final_features", [])
    mi = stages.get("mi_scores", {})
    top_perm = max(perm.values()) if perm else 0.0

    records = [
        {
            "pair": ticker,
            "feature": feat,
            "perm": perm.get(feat, 0.0),
            "mi": mi.get(feat, 0.0),
        }
        for feat in final
    ]
    msg = (f"OK | баров={n_bars} фич_raw={X.shape[1]} final={len(final)} "
           f"top_perm={top_perm:.5f}{spot_note}")
    return ticker, records, msg


# ─── Главный процесс ────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1,
                    help="Параллельных воркеров (процессов) по парам. Default=1 (последовательно). "
                         "При 15Gi RAM безопасно ≤6.")
    ap.add_argument("--threads-per-worker", type=int, default=0,
                    help="Потоков на воркер (FL_N_JOBS + OMP/BLAS). 0=не трогать env "
                         "(берётся из шелла). При --workers 6 ставь 4 → 6×4=24 ядра.")
    args = ap.parse_args()

    # Выставляем env ДО создания пула, чтобы форкнутые воркеры (и ленивый импорт
    # selection.py внутри run_pair) прочитали ограничение потоков.
    if args.threads_per_worker > 0:
        n = str(args.threads_per_worker)
        os.environ["FL_N_JOBS"] = n
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["NUMEXPR_NUM_THREADS"] = "1"

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("runs/feature_lab/F03_extrema") / f"batch_{stamp}_31p_1h"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Batch FL extrema: {len(ALL_PAIRS)} пар, workers={args.workers}, "
          f"threads/worker={args.threads_per_worker or 'env'}", flush=True)

    records: list[dict] = []
    done = 0

    if args.workers <= 1:
        # Последовательный режим (как раньше)
        for pair in ALL_PAIRS:
            ticker, recs, msg = run_pair(pair)
            done += 1
            print(f"[{done:2d}/{len(ALL_PAIRS)}] {ticker:10s} {msg}", flush=True)
            records.extend(recs)
    else:
        # Параллельно по парам. Пул НЕ закрываем через `with`: его join зависает —
        # форкнутые воркеры держат threadpool xgboost/openblas, которые не
        # завершаются чисто. Собираем результаты и делаем shutdown(wait=False),
        # а в конце main() — форс-выход (os._exit), т.к. все артефакты уже на диске.
        pool = ProcessPoolExecutor(max_workers=args.workers)
        futures = {pool.submit(run_pair, pair): pair for pair in ALL_PAIRS}
        for fut in as_completed(futures):
            ticker, recs, msg = fut.result()
            done += 1
            print(f"[{done:2d}/{len(ALL_PAIRS)}] {ticker:10s} {msg}", flush=True)
            records.extend(recs)
        pool.shutdown(wait=False, cancel_futures=True)

    # ─── Агрегация ──────────────────────────────────────────────────────────────

    print("\n\n=== АГРЕГАЦИЯ ===")

    if not records:
        print("Нет результатов!")
        print(f"\nРезультаты: {out_dir}")
        _finish(args.workers)
        return

    df_all = pd.DataFrame(records)
    df_all.to_csv(out_dir / "perm_all_pairs.csv", index=False)

    # Частота и медианный perm по всем парам
    agg = (
        df_all[df_all["perm"] > 0]
        .groupby("feature")["perm"]
        .agg(freq="count", median_perm="median")
        .sort_values("freq", ascending=False)
    )
    agg["freq_pct"] = (agg["freq"] / len(ALL_PAIRS) * 100).round(1)
    agg.to_csv(out_dir / "features_aggregated.csv")

    print(f"\nТоп-30 фич по частоте (из {len(ALL_PAIRS)} пар):")
    print(agg.head(30).to_string())

    # Группировка по group__ префиксу
    df_all["group"] = df_all["feature"].str.split("__").str[0]
    group_survival = df_all[df_all["perm"] > 0].groupby("group")["feature"].nunique()
    print("\n=== Выживаемость групп (уникальных фич в final) ===")
    print(group_survival.sort_values(ascending=False).to_string())

    # Сводная таблица по парам: кол-во финальных фич и есть ли swing_position
    pair_summary = df_all.groupby("pair").agg(
        n_final=("feature", "nunique"),
        has_swing=("group", lambda x: int("swing_position" in x.values)),
        top_perm=("perm", "max"),
    ).sort_values("top_perm", ascending=False)
    pair_summary.to_csv(out_dir / "pair_summary.csv")

    print("\n=== Итог по парам ===")
    print(pair_summary.to_string())

    print(f"\nРезультаты: {out_dir}")
    _finish(args.workers)


def _finish(workers: int) -> None:
    """Форс-выход при параллельном режиме: висящие воркеры не дают
    интерпретатору завершиться, но все CSV уже записаны. Сначала flush."""
    sys.stdout.flush()
    sys.stderr.flush()
    if workers > 1:
        os._exit(0)


if __name__ == "__main__":
    main()
