"""Этап 24, шаг 3: генератор конфигов ячеек g0 / g2 (long-only каскад, ETH 1h).

Матрица схлопнута до двух ячеек: шаг 1 (скрин расширения паттерна) отклонил все три варианта
`pattern_relax` по предзарегистрированному правилу, поэтому A3 в прогоны не идёт, и проверяется
только B1 — замена головы Ур.1.

  g0 (контроль) : s1_heads ["&-regime"], признаки Ур.1 — отбор base×regime
  g2            : s1_heads ["&-mfe"],    признаки Ур.1 — отбор base×mfe

Всё остальное идентично: набор Ур.2 (отбор base×meta), барьеры sl 1.5 / tp 3.75 × ATR14,
`meta_horizon` 24, `mfe_horizon` 24, MAE-12 параллельной головой, `side_mode=long_only`,
сид 42, порог снят (`meta_min_r = −999`) — знаменатель под офлайн-свип.

🔴 Дефект прежнего генератора, который здесь НЕ повторяется: `gen_ichi_clong.py` клал добавку
к Ур.2 в `feature_keep`, но НЕ в `cascade_params.s2_features` — колонка присутствовала в
матрице, а Stage-2 её не видел. Здесь `s2_features` и `feature_keep` строятся из одного списка.

Запуск: python3 user-data-ai/scripts/gen_e24.py
"""
from __future__ import annotations

import json
import os

# Пути через env — чтобы генерить и локально, и прямо на VPS-2 (там /root/freqtrade-ai/...)
ART = os.environ.get("E24_ART", "/home/dev/trade/user-data-ai/artifacts/e24")
BASE = os.environ.get("E24_BASE",
                      "/home/dev/trade/user-data-ai/configs/ichimoku_hyp/ichi_clong_c1_solo.json")
OUT_DIR = os.environ.get("E24_OUT", "/home/dev/trade/user-data-ai/configs/ichimoku_hyp")

PERIODS = {"2024": "20240101-20250101",
           "solo": "20250101-20260101",
           "oos26": "20260101-20260701"}

# (ячейка, голова Ур.1, файл отбора Ур.1, флаги dt_params)
# g2  — MFE без потолка (контроль идеи);
# g2a — MFE с потолком 3.0R (тейк 2.5 + запас 0.5);
# g2b — MFE с потолком 3.5R (тейк 2.5 + запас 1.0).
# Потолок задаётся dt_params.mfe_margin_rr; набор Ур.1 переотобран под КАЖДЫЙ потолок
# (правило линии: признаки под тот таргет, что предсказывает голова).
CELLS = {
    "g0": {"head": "&-regime", "s1": "e24_base_regime.json",
           "dt": {"use_regime_target": True, "use_mfe_target": False}},
    "g2": {"head": "&-mfe", "s1": "e24_base_mfe.json",
           "dt": {"use_regime_target": False, "use_mfe_target": True, "mfe_horizon": 24}},
    "g2a": {"head": "&-mfe", "s1": "e24_base_mfe_m05.json",
            "dt": {"use_regime_target": False, "use_mfe_target": True, "mfe_horizon": 24,
                   "mfe_margin_rr": 0.5}},
    "g2b": {"head": "&-mfe", "s1": "e24_base_mfe_m10.json",
            "dt": {"use_regime_target": False, "use_mfe_target": True, "mfe_horizon": 24,
                   "mfe_margin_rr": 1.0}},
    # тонкая карта потолка вокруг оптимума 3.0R (тренд: теснее лучше)
    "g2c": {"head": "&-mfe", "s1": "e24_base_mfe_m02.json",
            "dt": {"use_regime_target": False, "use_mfe_target": True, "mfe_horizon": 24,
                   "mfe_margin_rr": 0.25}},   # потолок 2.75R
    "g2d": {"head": "&-mfe", "s1": "e24_base_mfe_m08.json",
            "dt": {"use_regime_target": False, "use_mfe_target": True, "mfe_horizon": 24,
                   "mfe_margin_rr": 0.75}},   # потолок 3.25R
    # Этап 25: БИНАРНАЯ мета (метамаркировка Прадо) поверх лучшего Ур.1 (MFE-потолок 3.0R).
    # Ур.2 — свой набор под бинарный таргет (e24_base_meta_bin, 30 фич). Порог гейта в [0,1].
    "g2abin": {"head": "&-mfe", "s1": "e24_base_mfe_m05.json", "s2": "e24_base_meta_bin.json",
               "dt": {"use_regime_target": False, "use_mfe_target": True, "mfe_horizon": 24,
                      "mfe_margin_rr": 0.5, "meta_binary": True}},
    # контроль: бинарная мета поверх regime-Ур.1 (эффект бинаризации без MFE)
    "g0bin": {"head": "&-regime", "s1": "e24_base_regime.json", "s2": "e24_base_meta_bin.json",
              "dt": {"use_regime_target": True, "use_mfe_target": False, "meta_binary": True}},
    # ── ЭКСПЕРИМЕНТ 28/2 (2026-07-25): ДВУСТОРОННЯЯ линия (side_mode=both), 1h ──
    # Отбор Ур.1/Ур.2 на маске both (long∨short, метки сторона-нормированы). Ур.2 — свой
    # двусторонний набор e24_both_meta (30). Репер — лидер a@0.7 (этап 16). Контроль — та же
    # ячейка с regime-Ур.1 (архитектурный паритет, правило K0).
    "gb0": {"head": "&-regime", "s1": "e24_both_regime.json", "s2": "e24_both_meta.json",
            "side": "both",
            "dt": {"use_regime_target": True, "use_mfe_target": False}},
    "gb2a": {"head": "&-mfe", "s1": "e24_both_mfe_m05.json", "s2": "e24_both_meta.json",
             "side": "both",
             "dt": {"use_regime_target": False, "use_mfe_target": True, "mfe_horizon": 24,
                    "mfe_margin_rr": 0.5}},   # потолок 3.0R
}
# Какие ячейки генерировать в этом прогоне (g0/g2 уже обучены — по умолчанию только новые)
ONLY = [c for c in os.environ.get("E24_CELLS", "g2a,g2b").split(",") if c]


def load_feats(name: str) -> list:
    return list(json.load(open(os.path.join(ART, name)))["features"])


def main() -> None:
    base = json.load(open(BASE))

    for cell in ONLY:
        spec = CELLS[cell]
        s1 = load_feats(spec["s1"])
        s2 = load_feats(spec.get("s2", "e24_base_meta.json"))   # свой набор Ур.2, если задан
        keep = sorted(set(s1) | set(s2))
        groups = sorted({f.split("__")[0] for f in keep})
        print(f"[{cell}] голова Ур.1 {spec['head']}: s1={len(s1)} s2={len(s2)} "
              f"feature_keep={len(keep)} fl_groups={len(groups)}")
        print(f"      пересечение s1∩s2: {sorted(set(s1) & set(s2)) or '—'}")
        for tag, tr in PERIODS.items():
            cfg = json.loads(json.dumps(base))          # глубокая копия
            fa = cfg["freqai"]
            name = f"ichi_e24_{cell}_{tag}"

            fa["identifier"] = name
            fa["fl_groups"] = groups
            fa["feature_keep"] = keep
            fa["cascade_params"] = {
                "s1_heads": [spec["head"]],
                "s1_features": s1,
                "s2_features": s2,
                "k_folds": 3,
                "embargo": 48,
                "min_meta_samples": 300,
            }
            fa["dt_params"] = dict(fa["dt_params"])
            fa["dt_params"].update({"use_dual_family": True, "mae_horizon": 12,
                                    "meta_horizon": 24, "horizon": 72, **spec["dt"]})
            fa["entry_params"] = dict(fa["entry_params"])
            fa["entry_params"].update({"side_mode": spec.get("side", "long_only"),
                                       "pattern_relax": "none",
                                       "meta_min_r": -999.0, "mae_veto_max": None})

            cfg["bot_name"] = name
            cfg["timerange"] = tr
            json.dump(cfg, open(os.path.join(OUT_DIR, f"{name}.json"), "w"),
                      indent=1, ensure_ascii=False)
            print("  ->", f"{name}.json")


if __name__ == "__main__":
    main()
