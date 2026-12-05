"""Итог Э8 фазы B: топ-точки на трёх периодах, прирост от MAE-вето vs собственный контроль.

Решает контрольный период H1-2026: все семь предыдущих направлений линии выглядели убедительно
на 2025 и рассыпались на нём. Сравнение с Э5/Э6/Э7 невалидно (в dual 4 метки, NaN-хвосты режут
обучающую выборку иначе), поэтому прирост меряется ТОЛЬКО против своего контроля в той же паре.

Usage: python3 d8_phaseb_report.py
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

RES = Path("/root/freqtrade-ai/backtest_results")
PERIODS = [("2024", "20240101-20250101"), ("2025", "20250101-20260101"),
           ("H1-2026", "20260101-20260701")]
BASE = {"2024": (1.27, 1.83, 27), "2025": (1.50, 1.83, 38), "H1-2026": (0.50, 1.19, 65)}

# (подпись, точка с вето, её контроль)
PAIRS = [
    ("fx29  мета0.672 × MAE1.39", "sol_d8_f29_t672_m139", "sol_d8_f29_t672_ctl"),
    ("fx29  мета0.714 × MAE1.03", "sol_d8_f29_t714_m103", "sol_d8_f29_t714_ctl"),
    ("fx29×2лага м0.672 × 1.13", "sol_d8_f29l2_t672_m112", "sol_d8_f29l2_t672_ctl"),
    ("money мета0.736 × MAE1.13", "sol_d8_mny_t736_m112", "sol_d8_mny_t736_ctl"),
    ("топ10 мета0.672 × MAE1.13", "sol_d8_t10l0_t672_m112", "sol_d8_t10l0_t672_ctl"),
    ("топ10×2 м0.672 × MAE1.39", "sol_d8_t10l2_t672_m139", "sol_d8_t10l2_t672_ctl"),
    ("топ10×4 м0.672 × MAE1.39", "sol_d8_t10l4_t672_m139", "sol_d8_t10l4_t672_ctl"),
]


def metrics(cfg: str, tr: str) -> tuple[float, float, int] | None:
    for pref in ("D8B", "D8A", "D8G"):
        z = RES / f"{pref}_{cfg}_{tr}.zip"
        if z.exists():
            try:
                with zipfile.ZipFile(z) as f:
                    name = [n for n in f.namelist() if n.endswith(".json")
                            and "config" not in n and "market_change" not in n][0]
                    d = json.loads(f.read(name))
                s = d["strategy"][list(d["strategy"].keys())[0]]
                return (s.get("profit_total", 0.0) * 100,
                        s.get("profit_factor", float("nan")),
                        s.get("total_trades", 0))
            except Exception:
                return None
    return None


def fmt(r: tuple[float, float, int] | None) -> str:
    return "—" if r is None else f"{r[0]:+.2f}/{r[1]:.2f}/{r[2]}"


def main() -> None:
    print(f"baseline bl3107: " + " · ".join(
        f"{p} {BASE[p][0]:+.2f}/{BASE[p][1]:.2f}/{BASE[p][2]}" for p, _ in PERIODS))
    print(f"\n{'точка':<28}{'период':>9}{'с MAE':>18}{'без MAE':>18}{'прирост':>9}"
          f"{'vs base':>9}")
    print("-" * 92)
    for label, cfg_v, cfg_c in PAIRS:
        won_base = won_ctl = 0
        goal = 0
        for pname, tr in PERIODS:
            rv, rc = metrics(cfg_v, tr), metrics(cfg_c, tr)
            gain = f"{rv[0] - rc[0]:+.2f}" if (rv and rc) else "—"
            vsb = f"{rv[0] - BASE[pname][0]:+.2f}" if rv else "—"
            if rv and rc and rv[0] > rc[0]:
                won_ctl += 1
            if rv and rv[0] > BASE[pname][0]:
                won_base += 1
            if rv and rv[0] >= 1.0 and rv[1] >= 1.5:
                goal += 1
            print(f"{label if pname == '2024' else '':<28}{pname:>9}"
                  f"{fmt(rv):>18}{fmt(rc):>18}{gain:>9}{vsb:>9}")
        print(f"{'':<28}{'ИТОГ':>9}{'':>18}"
              f"{'бьёт контроль ' + str(won_ctl) + '/3':>18}"
              f"{'  base ' + str(won_base) + '/3':>9}{'  цель ' + str(goal) + '/3':>9}")
        print("-" * 92)
    print("цель = Profit ≥1% И PF ≥1.5 на периоде (у baseline 2/3)")


if __name__ == "__main__":
    main()
