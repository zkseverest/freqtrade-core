"""
DT-B Phase 0 — Oracle extrema на 5 скрининг-парах (XMR/AAVE/XRP/ETH/SUI).
Переиспользует batch_run_extrema.run_variant; ограничивает PAIRS до 5 и VARIANTS до order ∈ {8,12,16}
(time_stop 36h) — чтобы быстро снять предсказуемость extrema и чувствительность к order.

order=12 — целевой параметр DT-B (см. реестр dt_double_targets_btc_1h.yaml, journal DT_B.md).

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab.batch_run_extrema_dtb5
"""
import time
import numpy as np
import pandas as pd
from datetime import datetime

import target_lab.batch_run_extrema as bx
from target_lab.batch_run_extrema import run_variant

PAIRS = ["XMR/USDT:USDT", "AAVE/USDT:USDT", "XRP/USDT:USDT", "ETH/USDT:USDT", "SUI/USDT:USDT"]
VARIANTS = [
    {"name": "order8_ts36",  "target_params": {"order": 8,  "time_stop_h": 36}},
    {"name": "order12_ts36", "target_params": {"order": 12, "time_stop_h": 36}},  # ОСНОВНОЙ DT-B
    {"name": "order16_ts36", "target_params": {"order": 16, "time_stop_h": 36}},
]


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_dir = bx.ROOT / "runs" / "target_lab" / f"batch_{stamp}_extrema_dtb5_1h"
    batch_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    t0_global = time.time()
    for i, pair in enumerate(PAIRS, 1):
        pair_tag = pair.replace("/USDT:USDT", "").replace("/", "")
        pair_dir = batch_dir / pair_tag
        pair_dir.mkdir(exist_ok=True)
        try:
            df = bx.load_feather(bx.USERDATA_DIR, bx.EXCHANGE, pair, bx.TIMEFRAME,
                                 bx.CANDLE_TYPE, bx.TIMERANGE)
        except FileNotFoundError:
            print(f"[{i}/{len(PAIRS)}] {pair_tag:<8} — файл не найден, пропуск")
            continue
        for variant in VARIANTS:
            try:
                metrics, verdict = run_variant(df, variant, pair_dir, pair_tag)
                decision = verdict["decision"]
            except Exception as e:
                decision, metrics = f"ERROR: {e}", {}
            rows.append({
                "pair": pair_tag, "variant": variant["name"], "decision": decision,
                "oracle_sharpe": metrics.get("oracle", {}).get("sharpe", np.nan),
                "winrate": metrics.get("oracle", {}).get("winrate", np.nan),
                "tp_hit_rate": metrics.get("oracle", {}).get("tp_hit_rate", np.nan),
                "n_trades": metrics.get("oracle", {}).get("n_trades", 0),
                "ic": metrics.get("ic", np.nan),
                "ic_cond": metrics.get("ic_conditional", np.nan),
                "stability_std": metrics.get("stability", {}).get("std_sharpe", np.nan),
            })
        print(f"[{i}/{len(PAIRS)}] {pair_tag:<8} ✅")

    summary = pd.DataFrame(rows)
    summary.to_csv(batch_dir / "summary.csv", index=False)
    print(f"\n{'─'*64}\nГотово за {time.time()-t0_global:.0f}с → {batch_dir}\n")

    pd.set_option("display.width", 140)
    print("=== ПОЛНАЯ ТАБЛИЦА (5 пар × 3 order) ===")
    print(summary.to_string(index=False))

    print("\n=== Медианы по вариантам (order) ===")
    grp = summary.groupby("variant")[
        ["oracle_sharpe", "winrate", "tp_hit_rate", "ic", "ic_cond", "stability_std", "n_trades"]
    ].median()
    print(grp.to_string())

    print("\n=== Вердикты ===")
    print(summary["decision"].value_counts().to_string())


if __name__ == "__main__":
    main()
