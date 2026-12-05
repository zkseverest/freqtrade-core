"""
ПАКЕТ H / H-2.4 — поквартальная стабильность IC + FI (Kendall-tau).

Для одного identifier (обычно E1, train365) считает ДВА гейта пре-регистрации §7 H-0:
  ГЕЙТ (а) — quarterly-IC: median LAST val-IC по кварталам окна IS.
             SUCCESS: все квартала > shuffle-пол И min-квартал ≥ 0.5×медианы года.
  ГЕЙТ (б) — FI-стабильность: топ-30 фич (gain) на квартал, Kendall-tau смежных
             кварталов ≥ 0.4 И пересечение топ-20 ≥ 50% всех смежных пар.
Урок проекта: FI≠ценность → решают ОБА гейта вместе (а=«умеет стабильно», б=«на одном и том же»).

Запуск (в контейнере freqai — нужны xgboost/joblib/tensorboard + кастомные классы модели):
  docker run --rm -v /root/freqtrade-ai/models:/mnt/models \
    -v /root/freqtrade-ai/user_data/freqai_models:/custom \
    -v /root/freqtrade-ai/scripts:/scripts \
    --entrypoint python3 freqtrade-ai-freqtrade-freqai:latest \
    /scripts/eth_h_quarterly.py /mnt/models/<identifier> [ic_tag]
  ic_tag: validation-ic (t0, дефолт) | validation-ic-t1
"""
import glob
import os
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

# кастомные классы модели (_SeedEnsemble/_SubspaceEnsemble) для unpickle joblib
for _p in ("/custom", "/root/freqtrade-ai/user_data/freqai_models",
           os.path.expanduser("~/trade/user-data-ai/freqai_models")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
try:
    import XGBoostRegressorMultiTarget  # noqa: F401  (регистрирует классы для joblib)
except Exception:
    pass

data_dir = sys.argv[1]
ic_tag = sys.argv[2] if len(sys.argv) > 2 else "validation-ic"


def _quarter(ts: int) -> str:
    d = datetime.fromtimestamp(int(ts), tz=timezone.utc)
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


def _last_ic(tb_dir: str) -> float:
    from tensorboard.backend.event_processing import event_accumulator
    ea = event_accumulator.EventAccumulator(tb_dir)
    ea.Reload()
    if ic_tag not in ea.Tags().get("scalars", []):
        return float("nan")
    vals = [e.value for e in ea.Scalars(ic_tag)]
    return float(vals[-1]) if vals else float("nan")


def _fi_gain(model_path: str) -> dict:
    """FI gain одной модели (или усреднённо по под-моделям ансамбля)."""
    import joblib
    m = joblib.load(model_path)
    subs = getattr(m, "models", [m])  # _SeedEnsemble/_SubspaceEnsemble → .models
    agg = defaultdict(list)
    for sm in subs:
        booster = sm.get_booster() if hasattr(sm, "get_booster") else sm
        try:
            sc = booster.get_score(importance_type="gain")
        except Exception:
            continue
        for k, v in sc.items():
            agg[k].append(float(v))
    return {k: float(np.mean(v)) for k, v in agg.items()}


def _kendall_tau(a: list, b: list) -> float:
    """Kendall-tau по РАНГАМ общих фич двух топ-списков (порядок = ранг)."""
    common = [x for x in a if x in b]
    if len(common) < 3:
        return float("nan")
    ra = [a.index(x) for x in common]
    rb = [b.index(x) for x in common]
    from scipy.stats import kendalltau
    t = kendalltau(ra, rb).statistic
    return float(t) if t == t else float("nan")


def main():
    subdirs = sorted(glob.glob(f"{data_dir}/sub-train-*"))
    print(f"### H-2.4 quarterly  DIR={os.path.basename(data_dir)}  tag={ic_tag}  окон={len(subdirs)}")
    q_ic = defaultdict(list)
    q_fi = defaultdict(lambda: defaultdict(list))
    for sd in subdirs:
        base = os.path.basename(sd)
        try:
            ts = int(base.split("_")[-1])
        except ValueError:
            continue
        q = _quarter(ts)
        tb = os.path.join(sd, "tensorboard")
        if os.path.isdir(tb):
            ic = _last_ic(tb)
            if ic == ic:
                q_ic[q].append(ic)
        mp = glob.glob(f"{sd}/*_model.joblib")
        if mp:
            for k, v in _fi_gain(mp[0]).items():
                q_fi[q][k].append(v)

    quarters = sorted(q_ic.keys())
    # ── ГЕЙТ (а) quarterly-IC ──────────────────────────────────────────────
    print("\n[ГЕЙТ а] median LAST val-IC по кварталам:")
    med_by_q = {}
    for q in quarters:
        med_by_q[q] = statistics.median(q_ic[q])
        print(f"  {q}: median={med_by_q[q]:.4f}  (окон {len(q_ic[q])})")
    if med_by_q:
        year_med = statistics.median(list(med_by_q.values()))
        min_q = min(med_by_q.values())
        floor = 0.008  # 1h shuffle-пол; для 15m передать свой отдельным запуском s4floor
        gate_a = all(v > floor for v in med_by_q.values()) and (min_q >= 0.5 * year_med)
        print(f"  → год-медиана={year_med:.4f}, min-квартал={min_q:.4f} "
              f"(≥0.5×медианы={0.5*year_med:.4f}?), все>пол({floor})?  ГЕЙТ а: {'✅' if gate_a else '❌'}")

    # ── ГЕЙТ (б) FI Kendall-tau смежных кварталов ──────────────────────────
    print("\n[ГЕЙТ б] FI-стабильность (топ-30 gain, смежные кварталы):")
    tops = {}
    for q in quarters:
        agg = {k: float(np.mean(v)) for k, v in q_fi[q].items()}
        tops[q] = [k for k, _ in sorted(agg.items(), key=lambda x: -x[1])[:30]]
    taus, overlaps = [], []
    for a, b in zip(quarters, quarters[1:]):
        if not tops.get(a) or not tops.get(b):
            continue
        tau = _kendall_tau(tops[a], tops[b])
        ov = len(set(tops[a][:20]) & set(tops[b][:20])) / 20.0
        taus.append(tau)
        overlaps.append(ov)
        print(f"  {a}→{b}: Kendall-tau(топ30 общих)={tau:.3f}  overlap(топ20)={ov:.2f}")
    if taus:
        gate_b = all((t == t and t >= 0.4) for t in taus) and all(o >= 0.5 for o in overlaps)
        print(f"  → min-tau={np.nanmin(taus):.3f} (≥0.4?), min-overlap={min(overlaps):.2f} (≥0.5?)  "
              f"ГЕЙТ б: {'✅' if gate_b else '❌'}")

    print("\nВердикт H-2: SUCCESS(H-0 E1) требует ГЕЙТ а И ГЕЙТ б, затем OOS-IC ≥ базы §6.1.")


if __name__ == "__main__":
    main()
