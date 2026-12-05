#!/usr/bin/env python3
"""
Механическая сверка ЗНАЧЕНИЙ признаков и метки: лаборатория против движка (ошибка #43, 16.09.2026).

Лаборатория: `feature_lab.features.{ma_geometry, ma_geometry_ext, ma_cross_context}.build(df)` (крест из env
`MA_CROSS_PRIMARY`) и `target_lab.targets.ma_cross_outcome.compute`. Движок: `strategies_macross2h/fl_*.build(df, cross)`
после `set_scale(k)` (ключ `macross.feature_bars_scale`) и `MACrossFreqAI_2h.set_freqai_targets`. Обе стороны импортируют
`signals._ma_cross_core` под одним именем модуля, поэтому считаются в РАЗНЫХ процессах (подвызов `--side`), результат —
feather, затем сравнение. Критерий: по каждому признаку набора max|Δ| ≤ 1e-9 и одинаковая маска NaN; метка так же.

Запуск в docker на VPS-2:
  docker run --rm -v /root/freqtrade-ai/analytics:/freqtrade/analytics \
    -v /root/freqtrade-ai/strategies_macross2h:/freqtrade/user_data/strategies_macross2h \
    -v /root/freqtrade-ai/data:/freqtrade/data -v /root/freqtrade-ai/configs:/freqtrade/configs \
    -e PYTHONPATH=/freqtrade/analytics --entrypoint python freqtrade-ai-freqtrade-freqai:latest \
    /freqtrade/analytics/feature_lab/check_lab_engine_parity.py --pair BCH/USDT:USDT --tf 2h --cross 5/20/wma \
    --scale 2 --config /freqtrade/configs/pairs/m2h/fn1_bch_sv50.json --out /freqtrade/analytics/runs/m2h/parity

Выход: строка «паритет лаборатория↔движок: k/n признаков набора, метка OK|DIFF», таблица расхождений, код 0/1.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = ("ma_geometry", "ma_geometry_ext", "ma_cross_context")
TOL = 1e-9


def load_ohlcv(data_dir: str, pair: str, tf: str, start: str) -> pd.DataFrame:
    """OHLCV пары из feather freqtrade (futures), с даты `start`."""
    stem = pair.replace("/", "_").replace(":", "_")
    df = pd.read_feather(Path(data_dir) / f"{stem}-{tf}-futures.feather")
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df[df["date"] >= pd.Timestamp(start, tz="UTC")].sort_values("date").reset_index(drop=True)
    return df


def label_params(cfg: dict | None) -> dict:
    """Параметры метки из конфига движка (дефолты = дефолты движка/таргета)."""
    m = (cfg or {}).get("macross", {}) if cfg else {}
    max_bars = int(m.get("max_bars", 24))
    label_bars = int(m.get("label_bars", 0))
    return {"horizon": label_bars if label_bars > 0 else max_bars, "sl_mult": float(m.get("sl_mult", 1.5)),
            "tp_mult": float(m.get("tp_mult", 3.0)), "cost_frac": float(m.get("cost_frac", 0.0012)),
            "max_bars": max_bars, "label_bars": label_bars}


def side_lab(df: pd.DataFrame, cross: str, lp: dict) -> pd.DataFrame:
    """Признаки и метка лабораторией."""
    os.environ["MA_CROSS_PRIMARY"] = cross
    import importlib
    cols: dict[str, np.ndarray] = {"date": df["date"].to_numpy()}
    for g in GROUPS:
        mod = importlib.import_module(f"feature_lab.features.{g}")
        block = mod.build(df.copy())
        for c in block.columns:
            cols[f"{g}__{c}"] = block[c].to_numpy()
    # `target_lab.targets.*` импортируют `analytics.signals…` — нужен корень репозитория в sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from target_lab.targets import ma_cross_outcome, ma_cross_stop_survival
    cols["&-outcome"] = ma_cross_outcome.compute(df.copy(), horizon=lp["horizon"], sl_mult=lp["sl_mult"],
                                                 tp_mult=lp["tp_mult"], cost_frac=lp["cost_frac"]).to_numpy()
    # метка ГОЛОВЫ `sl` (§29.5): лаборатория `ma_cross_stop_survival` mode=sl_first ↔ движок `_build_heads()["sl"]`
    s, l, k = cross.split("/")
    cols["&-sl"] = ma_cross_stop_survival.compute(df.copy(), horizon=lp["horizon"], sl_mult=lp["sl_mult"], mode="sl_first",
                                                  short=int(s), long=int(l), kind=k, tp_mult=lp["tp_mult"]).to_numpy()
    return pd.DataFrame(cols)


def side_engine(df: pd.DataFrame, cross: str, scale: int, lp: dict, strat_dir: str) -> pd.DataFrame:
    """Признаки и метка движком 2h (модули fl_* с масштабом окон, метка через set_freqai_targets)."""
    sys.path.insert(0, strat_dir)
    import importlib
    s, l, k = cross.split("/")
    ctuple = (int(s), int(l), k)
    cols: dict[str, np.ndarray] = {"date": df["date"].to_numpy()}
    for g in GROUPS:
        mod = importlib.import_module(f"fl_{g}")
        mod.set_scale(scale)
        block = mod.build(df.copy(), ctuple)
        for c in block.columns:
            cols[f"{g}__{c}"] = block[c].to_numpy()
    from MACrossFreqAI_2h import MACrossFreqAI_2h
    obj = MACrossFreqAI_2h.__new__(MACrossFreqAI_2h)          # без __init__ IStrategy: нужны только поля метки
    obj.config = {"macross": {"short": int(s), "long": int(l), "kind": k, "cost_frac": lp["cost_frac"],
                              "label_bars": lp["label_bars"], "max_bars": lp["max_bars"]}, "freqai": {}}
    obj.sl_mult, obj.tp_mult = lp["sl_mult"], lp["tp_mult"]
    obj.max_bars, obj.label_bars = lp["max_bars"], lp["label_bars"]
    lab_df = obj.set_freqai_targets(df.copy(), {})
    cols["&-outcome"] = lab_df["&-outcome"].to_numpy()
    cols["&-sl"] = obj._build_heads(df.copy())["sl"]
    return pd.DataFrame(cols)


def compare(lab: pd.DataFrame, eng: pd.DataFrame, want: list[str] | None) -> tuple[list[dict], dict]:
    """Построчное сравнение колонок; want — признаки набора (без префикса `%-`) либо None = все."""
    cols = sorted((set(lab.columns) | set(eng.columns)) - {"date"})
    rows = []
    for c in cols:
        if c not in lab.columns or c not in eng.columns:
            rows.append({"col": c, "status": "MISSING_" + ("ENGINE" if c not in eng.columns else "LAB"),
                         "max_abs": np.nan, "n_diff": np.nan, "nan_mismatch": np.nan})
            continue
        a, b = lab[c].to_numpy(float), eng[c].to_numpy(float)
        na, nb = np.isnan(a), np.isnan(b)
        both = ~na & ~nb
        d = np.abs(a[both] - b[both])
        max_abs = float(d.max()) if both.any() else 0.0
        n_diff = int((d > TOL).sum())
        nan_mm = int((na != nb).sum())
        if c in ("&-outcome", "&-sl"):
            # метка: лаборатория даёт NaN там, где нет будущего окна (хвост) или ATR (прогрев); движок по
            # правилу #24 пишет 0.0 на всех барах вне события — это не расхождение формулы
            nan_mm = int((na & ~nb & (b != 0.0)).sum() + (~na & nb).sum())
        status = "OK" if (max_abs <= TOL and nan_mm == 0) else ("CONST_ENGINE" if (both.any() and np.nanstd(b) == 0.0) else "DIFF")
        rows.append({"col": c, "status": status, "max_abs": max_abs, "n_diff": n_diff, "nan_mismatch": nan_mm})
    rep = pd.DataFrame(rows).set_index("col")
    feats = [c for c in rep.index if not c.startswith("&-")]
    sel = [w for w in (want or feats) if w in rep.index or want]
    missing_in_report = [w for w in (want or []) if w not in rep.index]
    ok_feats = [c for c in sel if c in rep.index and rep.loc[c, "status"] == "OK"]
    label_ok = all(bool(rep.loc[c, "status"] == "OK") for c in ("&-outcome", "&-sl") if c in rep.index)
    summary = {"n_set": len(sel), "n_ok": len(ok_feats), "label_ok": label_ok, "missing": missing_in_report,
               "n_all": len(feats), "n_all_ok": int((rep.loc[feats, "status"] == "OK").sum())}
    return rep.reset_index().to_dict("records"), summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("--tf", default="2h")
    ap.add_argument("--cross", required=True, help="short/long/kind, напр. 5/20/wma")
    ap.add_argument("--scale", type=int, default=1, help="macross.feature_bars_scale движка")
    ap.add_argument("--config", default="", help="json конфига движка: набор (macross_head_cols) и параметры метки")
    ap.add_argument("--data-dir", default="/freqtrade/data/binance/futures")
    ap.add_argument("--strat-dir", default="/freqtrade/user_data/strategies_macross2h")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--out", default="/freqtrade/analytics/runs/m2h/parity")
    ap.add_argument("--side", choices=["lab", "engine", ""], default="")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text()) if a.config else None
    lp = label_params(cfg)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.pair.split('/')[0]}_{a.tf}_{a.cross.replace('/', '-')}_x{a.scale}"

    if a.side:
        df = load_ohlcv(a.data_dir, a.pair, a.tf, a.start)
        res = side_lab(df, a.cross, lp) if a.side == "lab" else side_engine(df, a.cross, a.scale, lp, a.strat_dir)
        res.to_feather(out / f"{tag}_{a.side}.feather")
        print(f"{a.side}: колонок {res.shape[1] - 1}, баров {len(res)}")
        return

    base = [sys.executable, str(Path(__file__).resolve())] + [x for x in sys.argv[1:]]
    for side in ("lab", "engine"):
        r = subprocess.run(base + ["--side", side], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"СБОЙ стороны {side}:\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}"); sys.exit(2)
        print(r.stdout.strip())
    lab = pd.read_feather(out / f"{tag}_lab.feather")
    eng = pd.read_feather(out / f"{tag}_engine.feather")
    want = None
    if cfg:
        hc = (cfg.get("freqai", {}) or {}).get("macross_head_cols", {}) or {}
        want = sorted({c[2:] if c.startswith("%-") else c for c in sum(hc.values(), [])}) or None
    rows, s = compare(lab, eng, want)
    rep = pd.DataFrame(rows)
    rep.to_csv(out / f"{tag}_report.csv", index=False)
    bad = rep[rep["status"] != "OK"]
    scope = rep[rep["col"].isin(want)] if want else rep
    lab_stat = {c: rep.set_index("col").loc[c, "status"] for c in ("&-outcome", "&-sl") if c in rep["col"].values}
    print(f"\nПАРИТЕТ лаборатория↔движок {a.pair} {a.tf} крест {a.cross} масштаб {a.scale}: "
          f"набор {s['n_ok']}/{s['n_set']} признаков OK, метки {lab_stat}; "
          f"все признаки трёх блоков {s['n_all_ok']}/{s['n_all']} OK; параметры метки {lp}")
    if s["missing"]:
        print("нет ни у одной стороны:", s["missing"])
    show = scope[scope["status"] != "OK"] if want else bad
    if not show.empty:
        print(show.sort_values("max_abs", ascending=False).head(40).to_string(index=False))
    ok = (s["n_ok"] == s["n_set"]) and s["label_ok"] and not s["missing"]
    print("ИТОГ:", "OK — можно запускать ML" if ok else "РАСХОЖДЕНИЕ — ML-прогоны запрещены до выравнивания")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
