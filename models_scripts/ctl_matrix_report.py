"""Сводка контрольного 2×2 (Этап 22): раскладывает вклад признаков и вклад архитектуры.

Читает четыре свипа (`c{side}_{cell}_sweep.csv`), берёт из каждого лучшую по `min_PF` ячейку
среди валидных (≥10 сделок на каждом периоде) и строит сравнение по парам:

  b0 vs b1 — признаки при двусторонней архитектуре
  d1 vs d2 — признаки при односторонней
  b0 vs d1 — архитектура на признаках лидера
  b1 vs d2 — архитектура на сторонних признаках

Дополнительно: сравнение при ОДИНАКОВОМ пороге (а не «каждому свой лучший») — это убирает
эффект разной подгонки порога и оставляет чистое сравнение конфигураций.

Запуск (в контейнере VPS-2): python3 /freqtrade/user_data/models/ctl_matrix_report.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

D = os.environ.get("S1_OUT", "/freqtrade/user_data/models/_long_s1")
CELLS = {"b0": ("both", "двустор. × признаки лидера"),
         "b1": ("both", "двустор. × признаки сторон"),
         "d1": ("long", "long-only × признаки лидера"),
         "d2": ("long", "long-only × признаки сторон")}
PER = ("2024", "2025", "2026H1")


def load(cell: str) -> pd.DataFrame:
    side = CELLS[cell][0]
    return pd.read_csv(f"{D}/c{side}_{cell}_sweep.csv")


def main() -> None:
    sw = {}
    for c in CELLS:
        try:
            sw[c] = load(c)
        except FileNotFoundError:
            print(f"[нет свипа] {c}")
    if len(sw) < 4:
        print("не все свипы готовы — сводка неполна")

    print("=" * 92)
    print("ЛУЧШАЯ ЯЧЕЙКА КАЖДОЙ КОНФИГУРАЦИИ (скрин; уровень завышен, сравнение корректно)")
    print("=" * 92)
    best = {}
    for c, df in sw.items():
        v = df[df["enough"]].sort_values("min_PF", ascending=False)
        if not len(v):
            continue
        r = v.iloc[0]
        best[c] = r
        mae = "off" if not np.isfinite(r["mae"]) else f"{r['mae']:.1f}"
        print(f"  {c} — {CELLS[c][1]:32s} thr {r['thr']:+.2f} / MAE {mae:>3s} | "
              + " | ".join(f"{p} PF {r[f'PF_{p}']:.2f} (n{int(r[f'n_{p}'])})" for p in PER)
              + f" | min_PF {r['min_PF']:.2f}")
        n15 = int((df["enough"] & (df["min_PF"] >= 1.5)).sum())
        print(f"       ячеек min_PF ≥ 1.5: {n15} из {int(df['enough'].sum())}")

    print("\n" + "=" * 92)
    print("РАЗЛОЖЕНИЕ ЭФФЕКТОВ по min_PF лучших ячеек")
    print("=" * 92)
    pairs = (("b0", "b1", "ПРИЗНАКИ при двусторонней (лидер → стороны)"),
             ("d1", "d2", "ПРИЗНАКИ при односторонней (лидер → стороны)"),
             ("b0", "d1", "АРХИТЕКТУРА на признаках лидера (двустор. → long-only)"),
             ("b1", "d2", "АРХИТЕКТУРА на признаках сторон (двустор. → long-only)"))
    for a, b, label in pairs:
        if a in best and b in best:
            d = best[b]["min_PF"] - best[a]["min_PF"]
            print(f"  {label:56s} Δmin_PF = {d:+.2f}  ({a} {best[a]['min_PF']:.2f} → "
                  f"{b} {best[b]['min_PF']:.2f})")

    print("\n" + "=" * 92)
    print("ТО ЖЕ ПРИ ОДИНАКОВОМ ПОРОГЕ (без подгонки порога под каждую конфигурацию)")
    print("=" * 92)
    common = None
    for c, df in sw.items():
        keys = set(zip(df.loc[df["enough"], "thr"], df.loc[df["enough"], "mae"].fillna(-9)))
        common = keys if common is None else (common & keys)
    if not common:
        print("  общих валидных ячеек нет")
        return
    rows = []
    for thr, mae in sorted(common):
        rec = {"thr": thr, "mae": mae}
        for c, df in sw.items():
            m = (df["thr"] == thr) & (df["mae"].fillna(-9) == mae)
            rec[c] = float(df.loc[m, "min_PF"].iloc[0])
        rows.append(rec)
    t = pd.DataFrame(rows)
    t["Δпризнаки_двустор"] = t["b1"] - t["b0"]
    t["Δпризнаки_односторон"] = t["d2"] - t["d1"]
    t["Δархитект_лидер"] = t["d1"] - t["b0"]
    t["Δархитект_стороны"] = t["d2"] - t["b1"]
    print(t.sort_values("b0", ascending=False).head(12).to_string(
        index=False, float_format=lambda v: f"{v:+.2f}"))
    print("\n  МЕДИАНЫ по всем общим ячейкам:")
    for col in ("Δпризнаки_двустор", "Δпризнаки_односторон",
                "Δархитект_лидер", "Δархитект_стороны"):
        print(f"    {col:24s} {t[col].median():+.3f}")


if __name__ == "__main__":
    main()
