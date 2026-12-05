"""
Бриф MACross2h Tier4 v4 §15.2 S3 — доля меток, «разрешившихся» до горизонта H, на крестах каркаса OP (EMA 10/40, стоп 3 ATR, тейк 6 ATR) по годам:
тейк первым (`ma_cross_outcome` tp_first), стоп первым (sl_first; рядом — `ma_cross_stop_survival` sl_first, метка головы sl движка), тайм-аут (`timeout`).
Кресты и данные — `_t4v31_op_engine.prepare` (те же, что у стенда S3). Без модели. Выход — `<out_dir>/resolve.json` и печать таблицы.
Запуск — VPS-2, docker, env MA_CROSS_PRIMARY=10/40/ema, cwd = analytics:
  python -m target_lab._t4v4_s3_resolve --config target_lab/configs/t4v4_s3_engine.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from target_lab import _t4v2_op_l0_screen as l0
from target_lab._t4v31_op_engine import prepare

TP_H = (12, 18, 24, 36, 48)
SL_H = (12, 24, 36, 48)
YEARS = (2023, 2024, 2025, 2026)


def share(spec: dict, P: dict, sl_mult: float) -> dict:
    """Доля единиц метки на крестах по годам (2023 — весь год; 2026 — январь–сентябрь)."""
    y, _, _ = l0.build_label(spec, P["df"], P["d"], sl_mult)
    y = y[P["d"] != 0]
    idx = pd.DatetimeIndex(y.index)
    out = {}
    for yr in YEARS:
        s = y[(idx.year == yr) & (idx < pd.Timestamp("2026-10-01", tz=idx.tz))]
        out[str(yr)] = {"n": int(s.notna().sum()), "share": round(float(s.mean()), 4) if s.notna().any() else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    P = prepare(cfg)
    slm, tpm = float(cfg["frame"]["sl_mult"]), float(cfg["frame"]["tp_mult"])
    res: dict = {}
    for H in sorted(set(TP_H) | set(SL_H)):
        base = {"horizon": H, "sl_mult": slm, "tp_mult": tpm, "cost_frac": 0.0012}
        r = {m: share({"name": f"{m}{H}", "module": "ma_cross_outcome", "dir": "native", "params": {**base, "mode": m}}, P, slm)
             for m in ("tp_first", "sl_first", "timeout")}
        r["slf_survival"] = share({"name": f"slf{H}", "module": "ma_cross_stop_survival", "dir": "native",
                                   "params": {"horizon": H, "mode": "sl_first", "sl_mult": slm, "tp_mult": tpm}}, P, slm)
        res[str(H)] = r
        print(f"H {H:2d} ({2 * H} ч): " + " | ".join(
            f"{yr}: тейк {r['tp_first'][str(yr)]['share']:.2f} · стоп {r['sl_first'][str(yr)]['share']:.2f} (slf {r['slf_survival'][str(yr)]['share']:.2f}) · "
            f"тайм-аут {r['timeout'][str(yr)]['share']:.2f} (n {r['timeout'][str(yr)]['n']})" for yr in YEARS), flush=True)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "resolve.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
