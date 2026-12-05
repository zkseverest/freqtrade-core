"""IC-скоринг диагностической батареи «4 сигнатуры».

Читает per-window TensorBoard event-файлы одного прогона (identifier) и выводит
честный дискриминатор сигнала: median LAST val-IC, %NEGATIVE окон, разбивку по парам.

Запуск (в контейнере freqai, чтобы был tensorboard):
    docker run --rm \
      -v /root/freqtrade-ai/models:/mnt/models \
      -v /home/dev/trade/user-data-ai/scripts:/scripts \
      --entrypoint python3 freqtrade-ai-freqtrade-freqai:latest \
      /scripts/ic_battery_score.py /mnt/models/<identifier>

Требует прогон с save_backtest_models=true + activate_tensorboard=true
(иначе sub-train-*/tensorboard/ с тегом validation-ic не создаётся).

ВАЖНО (калибровка 2026-06-11): для вердикта смотреть LAST val-IC и %NEGATIVE,
НЕ peak — peak смещён вверх селекцией по ~40 чекпойнтам шумной кривой
(у негативного контроля peak≈0.095 выглядит как сигнал, а last≈0.004 — честный 0).
"""
import sys
import glob
import os
import statistics
from collections import defaultdict

from tensorboard.backend.event_processing import event_accumulator

data_dir = sys.argv[1]
# argv[2] — тег IC-скаляра. По умолчанию "validation-ic" = первый таргет (sharpe).
# Для второго ортогонального таргета DT передать "validation-ic-t1".
ic_tag = sys.argv[2] if len(sys.argv) > 2 else "validation-ic"
dirs = sorted(glob.glob(f"{data_dir}/sub-train-*/tensorboard"))
print(f"IC-тег: {ic_tag}")
stats = {"collapse": 0, "overfit": 0, "good": 0, "negative": 0}
rows = []
for d in dirs:
    ea = event_accumulator.EventAccumulator(d)
    ea.Reload()
    if ic_tag not in ea.Tags().get("scalars", []):
        continue
    v = [(e.step, e.value) for e in ea.Scalars(ic_tag)]
    if not v:
        continue
    peak_t, peak_v = max(v, key=lambda x: x[1])
    last_v = v[-1][1]
    if last_v < -0.02:
        diag = "negative"
    elif last_v < 0.02 and peak_v > 0.05:
        diag = "collapse"
    elif peak_v - last_v > 0.04:
        diag = "overfit"
    else:
        diag = "good"
    stats[diag] += 1
    name = os.path.basename(os.path.dirname(d)).replace("sub-train-", "")
    rows.append((name.split("_")[0], peak_v, last_v))

total = sum(stats.values())
print(f"DIR={os.path.basename(data_dir)}  окон={total}")
for k, vv in stats.items():
    print(f"  {k:<10}: {vv:>3}/{total} ({100 * vv // total if total else 0}%)")
allpeaks = [r[1] for r in rows]
alllast = [r[2] for r in rows]
if allpeaks:
    print(f"  ОБЩАЯ median LAST val-IC = {statistics.median(alllast):.4f}  "
          f"(peak={statistics.median(allpeaks):.4f} — НЕ использовать для вердикта)")
by = defaultdict(list)
for p, pv, lv in rows:
    by[p].append(lv)
print("  по парам median LAST: " + " ".join(
    f"{p}={statistics.median(v):.3f}" for p, v in sorted(by.items())))
