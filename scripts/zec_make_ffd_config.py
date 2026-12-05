"""Генератор конфигов трека B (FFD, López de Prado гл. 5) для линии ZEC.

Собирает конфиги четырёх плеч A/B1/B2/C из калибровочного `zec_ml0_cal.json`,
меняя ТОЛЬКО состав `feature_keep` (+ `fl_groups` при добавлении группы fracdiff),
пороги гейтов, сид и identifier. Всё остальное — барьеры, веса, гиперпараметры,
walk-forward — наследуется от базы без изменений, чтобы единственным отличием плеч
был фичсет.

Плечи (журнал `LopezDePrado_Methods_Research.md`, пре-регистрация B2):
  A  — 30 инкумбентов Z-4                    (baseline, FFD нет)
  B1 — 30 инкумбентов + 5 FFD  = 35 фич      (добавление: чистая атрибуция)
  B2 — 15 сильнейших инкумбентов + 5 FFD = 20 фич  (доля FFD 25%)
  C  — 15 сильнейших инкумбентов = 15 фич    (КОНТРОЛЬ к B2: отделяет эффект FFD
                                              от эффекта усечения набора)

Запуск:
  .venv/bin/python user-data-ai/scripts/zec_make_ffd_config.py --arm B1 --mode cal
  .venv/bin/python user-data-ai/scripts/zec_make_ffd_config.py --arm B1 --meta 0.022 \
      --mae 1.06 --seed 42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CFGDIR = Path("/home/dev/trade/user-data-ai/configs/zec")
BASE = CFGDIR / "zec_ml0_cal.json"
SELECT = Path("/home/dev/trade/user-data-ai/runs/zec_z4/zec_select_meta.json")

# Отобранные FFD-признаки (B1b: гейт линии + corr-prune 0.90; потолок неизбыточности — 5)
FFD_FEATURES = [
    "fracdiff__mfv_d04",
    "fracdiff__intrabar_d06",
    "fracdiff__ret_sign_d05",
    "fracdiff__mfv_d06",
    "fracdiff__intrabar_d04",
]
N_STRONG = 15   # сколько сильнейших инкумбентов оставляют плечи B2/C


def build_keep(arm: str) -> tuple[list[str], bool]:
    """→ (feature_keep, нужна ли группа fracdiff в fl_groups)."""
    inc = json.loads(SELECT.read_text())["features"]   # порядок = по силе отбора Z-4
    if arm == "A":
        return list(inc), False
    if arm == "B1":
        return list(inc) + FFD_FEATURES, True
    if arm == "B2":
        return inc[:N_STRONG] + FFD_FEATURES, True
    if arm == "C":
        return inc[:N_STRONG], False
    raise SystemExit(f"неизвестное плечо: {arm}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["A", "B1", "B2", "C"])
    ap.add_argument("--mode", choices=["cal", "run"], default="run",
                    help="cal — гейты выключены (снятие квантилей предсказаний)")
    ap.add_argument("--meta", type=float, default=None, help="meta_min_r (для mode=run)")
    ap.add_argument("--mae", type=float, default=None, help="mae_veto_max (для mode=run)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = json.loads(BASE.read_text())
    fa = cfg["freqai"]

    keep, need_ffd = build_keep(args.arm)
    fa["feature_keep"] = keep
    groups = list(fa.get("fl_groups", []))
    if need_ffd and "fracdiff" not in groups:
        groups.append("fracdiff")
    if not need_ffd and "fracdiff" in groups:
        groups.remove("fracdiff")
    fa["fl_groups"] = sorted(groups)

    if args.mode == "cal":
        name = f"zec_ffd_{args.arm}_cal"
        fa["entry_params"]["meta_min_r"] = -999.0
        fa["entry_params"]["mae_veto_max"] = 999.0
    else:
        if args.meta is None or args.mae is None:
            raise SystemExit("для mode=run обязательны --meta и --mae")
        name = f"zec_ffd_{args.arm}_s{args.seed}"
        fa["entry_params"]["meta_min_r"] = args.meta
        fa["entry_params"]["mae_veto_max"] = args.mae

    fa["identifier"] = name
    cfg["bot_name"] = name
    fa["model_training_parameters"]["seed"] = args.seed

    path = CFGDIR / f"{name}.json"
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    n_ffd = sum(1 for f in keep if f.startswith("fracdiff__"))
    print(f"{path.name}: плечо {args.arm}, {len(keep)} фич "
          f"(FFD {n_ffd} = {100 * n_ffd / len(keep):.0f}%), seed {args.seed}, "
          f"meta {fa['entry_params']['meta_min_r']}, mae {fa['entry_params']['mae_veto_max']}, "
          f"fl_groups {len(fa['fl_groups'])}")


if __name__ == "__main__":
    main()
