"""FI-аудит Stage-2 (мета) каскада CascadeIchimokuXGB (Эксп.28/3 шаг C).

Вопрос: получают ли OOF-предсказания голов Ур.1 (regime_pred, mfe_pred) ВЫСОКИЙ gain в мете
против сырых фич — или тонут в них (разбавление)? Правило: FI per-pair (здесь пара одна — ETH).

Грузит обученную модель каскада (последний sub-train), достаёт Stage-2 XGBRegressor-ансамбль,
считает gain-importance (усреднённо по ансамблю), маппит индексы фич на имена
[s2_features..., <head>_pred...] (порядок column_stack: сырые s2, затем головы в порядке s1_heads).

Запуск (в контейнере с xgboost/joblib):
  CFI_MODELS=/freqtrade/user_data/models CFI_ID=<identifier> python3 cascade_fi_audit.py
"""
from __future__ import annotations

import glob
import os
import sys

import joblib
import numpy as np

MODELS = os.environ.get("CFI_MODELS", "/freqtrade/user_data/models")
IDENT = os.environ.get("CFI_ID", "")


def find_model(ident: str) -> str:
    pats = [f"{MODELS}/{ident}/sub-train-*/*_model.joblib",
            f"{MODELS}/{ident}/sub-train-*/*.joblib",
            f"{MODELS}/{ident}/**/*.joblib"]
    for p in pats:
        fs = sorted(glob.glob(p, recursive=True))
        if fs:
            return fs[-1]     # последний sub-train
    raise SystemExit(f"модель не найдена для {ident} в {MODELS}")


def unwrap(obj):
    """Достать _CascadeV2 из FreqAI-обёртки (obj.model | obj)."""
    for attr in ("model", "_model"):
        if hasattr(obj, attr) and hasattr(getattr(obj, attr), "stage2"):
            return getattr(obj, attr)
    return obj if hasattr(obj, "stage2") else None


def main() -> None:
    if not IDENT:
        raise SystemExit("задайте CFI_ID=<identifier>")
    mf = find_model(IDENT)
    obj = joblib.load(mf)
    cas = unwrap(obj)
    if cas is None:
        raise SystemExit(f"в {mf} нет _CascadeV2 (нет .stage2). Тип: {type(obj)}")

    s2_cols = list(getattr(cas, "s2_cols", []))
    # имена голов: s1_heads → <head без '&-'>_pred, в порядке column_stack
    heads = list(getattr(cas, "s1_heads", getattr(cas, "reg_label_names", [])))
    head_names = [h.replace("&-", "") + "_pred" for h in heads]
    feat_names = s2_cols + head_names
    n_expected = len(feat_names)

    # усреднить gain по ансамблю Stage-2
    agg: dict = {}
    n_models = 0
    for m in cas.stage2:
        try:
            booster = m.get_booster()
            score = booster.get_score(importance_type="gain")
        except Exception as exc:
            print(f"  [skip модель ансамбля]: {exc}"); continue
        n_models += 1
        for k, v in score.items():
            idx = int(k[1:]) if k.startswith("f") else None
            if idx is None:
                continue
            agg[idx] = agg.get(idx, 0.0) + float(v)
    if not agg:
        raise SystemExit("gain пуст — модель не даёт importance")
    for k in agg:
        agg[k] /= max(1, n_models)
    total = sum(agg.values())

    rows = []
    for idx, g in agg.items():
        nm = feat_names[idx] if idx < n_expected else f"f{idx}"
        rows.append((g, g / total * 100, nm, idx))
    rows.sort(reverse=True)

    print(f"=== FI-аудит Stage-2 (мета) {IDENT} ===")
    print(f"модель: {mf}")
    print(f"фич Stage-2: {len(s2_cols)} сырых + {len(head_names)} голов ({head_names}) "
          f"= {n_expected}; ансамбль {n_models}\n")
    print(f"{'ранг':4s} {'gain%':>7s}  признак")
    for r, (g, pct, nm, idx) in enumerate(rows, 1):
        tag = "  ← ГОЛОВА Ур.1" if nm in head_names else ""
        print(f"{r:>3d}  {pct:>6.2f}%  {nm}{tag}")
    # сводка по головам
    head_pct = sum(pct for g, pct, nm, idx in rows if nm in head_names)
    head_ranks = {nm: r for r, (g, pct, nm, idx) in enumerate(rows, 1) if nm in head_names}
    print(f"\nСУММА gain голов Ур.1: {head_pct:.1f}% | ранги: {head_ranks}")
    print(f"→ {'контекст в ТОПе (не тонет)' if head_pct > 100/n_expected*len(head_names) else 'контекст НИЖЕ среднего (разбавление)'}")


if __name__ == "__main__":
    main()
