#!/usr/bin/env python3
"""
Сверка МЕТОК стратегий с модулями Target Lab по значениям (правило #47, 17.09.2026).

Для каждого семейства движков считает все его метки кодом самого движка и кандидатов из
`analytics/target_lab/targets/*` на одном OHLCV, сравнивает на барах события (крест / Ишимоку-гейт):
доля точных совпадений, max|Δ|, Spearman, расхождение NaN. Вердикт:
  «= бит-в-бит» — max|Δ| ≤ 1e-9 и NaN совпадают (с учётом нулей движка вне окна, правило #24);
  «≈ ранги»     — значения отличаются, Spearman ≥ 0.999 (масштаб/сдвиг: отбор по MI/перестановкам не меняется);
  «≠»           — другая метка;
  «нет модуля»  — кандидата в лаборатории нет.

Семейства: macross2h (strategies_macross2h/MACrossFreqAI_2h), macross4h (strategies_macross/MACrossFreqAI_4h),
ichimoku_eth (strategies/IchimokuFreqAI_4h_ETH; метки vol/regime/trend_slope — только тут), ichimoku_zec
(strategies_zec/IchimokuZEC), ichimoku_sol (strategies_sol/IchimokuSOL; классы money). Ишимоку: --relax, --side-mode.
Стороны считаются в разных процессах (у движков свои пакеты `signals`).

Запуск на VPS-2 (docker):
  docker run --rm -v /root/freqtrade-ai:/w -e PYTHONPATH=/w/analytics:/w --entrypoint python IMG \
    /w/analytics/target_lab/check_label_parity.py --family macross2h --pair ZEC/USDT:USDT --tf 2h \
    --cross 5/20/ema --sl 3.0 --tp 6.0 --max-bars 36 --label-bars 24
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOL = 1e-9
ROOT = Path(__file__).resolve().parents[2]          # корень, где лежит пакет `analytics`
STRAT = {"macross2h": ("strategies_macross2h", "MACrossFreqAI_2h", "MACrossFreqAI_2h"),
         "macross4h": ("strategies_macross", "MACrossFreqAI_4h", "MACrossFreqAI_4h"),
         "ichimoku_eth": ("strategies", "IchimokuFreqAI_4h_ETH", "IchimokuFreqAI_4h_ETH"),
         "ichimoku_zec": ("strategies_zec", "IchimokuZEC", "IchimokuZEC"),
         "ichimoku_sol": ("strategies_sol", "IchimokuSOL", "IchimokuSOL")}
CLASS_MODES = {"ichimoku_eth": ["m3"], "ichimoku_zec": ["m3", "binary"], "ichimoku_sol": ["m3", "binary", "money"]}
F32 = {"trend_slope", "vol_ratio_ratio", "vol_ratio_log", "vol_ratio_percentile", "regime"}   # движок пишет float32

# метка движка → [(ключ кандидата лаборатории, пояснение)]; пустой список = модуля нет
MAP_MACROSS = {
    "outcome":        [("mo_r", "ma_cross_outcome mode=r")],
    "head_tp":        [("h_tp", "ma_cross_outcome mode=tp_first (горизонт головы)")],
    "head_sl":        [("h_sl", "ma_cross_outcome mode=sl_first (горизонт головы)"),
                       ("h_slf", "ma_cross_stop_survival mode=sl_first (горизонт головы)")],
    "head_to":        [("h_to", "ma_cross_outcome mode=timeout (горизонт головы)")],
    "head_r":         [("h_r", "ma_cross_outcome mode=r (горизонт головы; голова r — 18.09.2026, блок D)")],
    "tb3":            [("mo_tb3", "ma_cross_outcome mode=tb3 (tp/sl/to одной колонкой)")],
    "head_mfe":       [("h_mfe", "ma_cross_quality mode=mfe (горизонт головы)")],
    "head_mae":       [("h_mae_neg", "−ma_cross_quality mode=mae (горизонт головы)"),
                       ("h_mae", "ma_cross_quality mode=mae (без знака, горизонт головы)")],
    "stopsurv":       [("ms_margin", "ma_cross_stop_survival mode=margin")],
    "quality_mfe":    [("mq_mfe", "ma_cross_quality mode=mfe")],
    "quality_mae":    [("mq_mae_neg", "−ma_cross_quality mode=mae"), ("mq_mae", "ma_cross_quality mode=mae (без знака)")],
    "regime_persist": [("mp_rp", "ma_cross_path mode=regime_persist"), ("rp", "regime_persistence ema_fast=short ema_slow=long")],
    "fwd_eff":        [("mp_fe", "ma_cross_path mode=fwd_eff"), ("fe", "forward_efficiency")],
    "outcome_pct":    [("mo_pct", "ma_cross_outcome mode=pct")],
    "tb3_signed":     [("tb", "triple_barrier TP_K=tp_mult (симметричный, без стопа)")],
}
MAP_ICHI = {
    "meta_r":        [("im", "ichimoku_meta_outcome mode=r")],
    "meta_binary":   [("im_bin", "ichimoku_meta_outcome mode=binary")],
    "cls_m3_tp":     [("im_ctp", "ichimoku_meta_outcome mode=cls_tp")],
    "cls_m3_sl":     [("im_csl", "ichimoku_meta_outcome mode=cls_sl")],
    "cls_m3_timeout": [("im_cto", "ichimoku_meta_outcome mode=cls_timeout")],
    "cls_binary_tp": [("im_ctp", "ichimoku_meta_outcome mode=cls_tp")],
    "cls_money_win": [("im_win", "ichimoku_meta_outcome mode=money_win")],
    "mae_r":         [("ie_mae", "ichimoku_excursion mode=mae"),
                      ("ex_mae_side_r", "excursion_atr mode=mae по стороне гейта / sl (старый составной)")],
    "mfe_r":         [("ie_mfe", "ichimoku_excursion mode=mfe")],
    "mfe_r_cap":     [("ie_mfe_cap", "ichimoku_excursion mode=mfe mfe_margin_rr=0.5")],
    "trend_slope":   [("pt_slope", "price_trajectory slope normalize atr_method=wilder clip_atr=8 points=quarters")],
    "vol_ratio_ratio":      [("ar_ratio", "atr_ratio mode=ratio")],
    "vol_ratio_log":        [("ar_log", "atr_ratio mode=log")],
    "vol_ratio_percentile": [("ar_pct", "atr_ratio mode=percentile rank_win=200")],
    "regime":        [("rp_ewm", "regime_persistence ema_method=ewm 50/200")],
    "gate_any":      [("lab_gate", "ichimoku_meta_outcome.gates (analytics.signals ichimoku_long|short)")],
}


def parse_head_bars(txt: str) -> dict[str, int]:
    """`mae=12,tp=24` → {"mae": 12, "tp": 24} (пер-головные горизонты движка 2h, `macross.head_bars`)."""
    return {k.strip(): int(v) for k, v in (kv.split("=") for kv in txt.split(",") if kv.strip())}


def load(data_dir: str, pair: str, tf: str) -> pd.DataFrame:
    stem = pair.replace("/", "_").replace(":", "_")
    df = pd.read_feather(Path(data_dir) / f"{stem}-{tf}-futures.feather")
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df.sort_values("date").reset_index(drop=True)


def engine_macross(a: argparse.Namespace, df: pd.DataFrame) -> dict[str, np.ndarray]:
    sub, modname, clsname = STRAT[a.family]
    sys.path.insert(0, str(Path(a.root) / sub))
    mod = importlib.import_module(modname)
    cls = getattr(mod, clsname)
    s, l, k = a.cross.split("/")
    base = {"macross": {"short": int(s), "long": int(l), "kind": k, "cost_frac": a.cost,
                        "max_bars": a.max_bars, "label_bars": a.label_bars, "target": "outcome"}, "freqai": {}}
    hb = parse_head_bars(a.head_bars)
    if hb:
        base["macross"]["head_bars"] = hb
    obj = cls.__new__(cls)
    obj.config = copy.deepcopy(base)
    obj.sl_mult, obj.tp_mult, obj.max_bars = a.sl, a.tp, a.max_bars
    obj.label_bars = a.label_bars
    out: dict[str, np.ndarray] = {}
    out["outcome"] = obj.set_freqai_targets(df.copy(), {})["&-outcome"].to_numpy(float)
    heads = obj._build_heads(df.copy())
    for h in ("tp", "sl", "to", "mfe", "mae", "r"):
        if h in heads:                                                # `r` есть только у движка 2h (18.09.2026)
            out[f"head_{h}"] = np.asarray(heads[h], float)
    kinds = ["stopsurv", "quality_mfe", "quality_mae", "regime_persist", "fwd_eff"]
    if a.family == "macross2h":
        kinds.append("outcome_pct")
    for kd in kinds:
        obj.config = copy.deepcopy(base)
        obj.config["macross"]["target"] = kd
        out[kd] = obj.set_freqai_targets(df.copy(), {})["&-outcome"].to_numpy(float)
    core = sys.modules.get("signals._ma_cross_core")
    cd = core.cross_dir(df, int(s), int(l), k).to_numpy(float)
    out["tb3"] = out["head_tp"] - out["head_sl"]                    # +1 тейк, −1 стоп, 0 таймаут
    out["tb3_signed"] = cd * (out["head_tp"] - out["head_sl"])     # +d тейк, −d стоп, 0 таймаут (знак = сторона)
    out["_event"] = (cd != 0).astype(float)
    return out


def lab_macross(a: argparse.Namespace, df: pd.DataFrame) -> dict[str, np.ndarray]:
    sys.path.insert(0, str(ROOT))
    from analytics.target_lab.targets import (forward_efficiency as fe, ma_cross_outcome as mo, ma_cross_path as mp,
                                              ma_cross_quality as mq, ma_cross_stop_survival as ms,
                                              regime_persistence as rp, triple_barrier as tb)
    s, l, k = a.cross.split("/")
    kw = dict(short=int(s), long=int(l), kind=k)
    H = a.label_bars if (a.family == "macross2h" and a.label_bars > 0) else a.max_bars
    o = {}
    o["mo_r"] = mo.compute(df.copy(), horizon=H, sl_mult=a.sl, tp_mult=a.tp, cost_frac=a.cost, mode="r", **kw)
    o["mo_tp"] = mo.compute(df.copy(), horizon=H, sl_mult=a.sl, tp_mult=a.tp, cost_frac=a.cost, mode="tp_first", **kw)
    o["mo_sl"] = mo.compute(df.copy(), horizon=H, sl_mult=a.sl, tp_mult=a.tp, cost_frac=a.cost, mode="sl_first", **kw)
    for md, key in (("timeout", "mo_to"), ("tb3", "mo_tb3"), ("pct", "mo_pct")):
        o[key] = mo.compute(df.copy(), horizon=H, sl_mult=a.sl, tp_mult=a.tp, cost_frac=a.cost, mode=md, **kw)
    o["mp_rp"] = mp.compute(df.copy(), horizon=H, mode="regime_persist", **kw)
    o["mp_fe"] = mp.compute(df.copy(), horizon=H, mode="fwd_eff", **kw)
    o["ms_slf"] = ms.compute(df.copy(), horizon=H, sl_mult=a.sl, mode="sl_first", tp_mult=a.tp, **kw)
    o["ms_margin"] = ms.compute(df.copy(), horizon=H, sl_mult=a.sl, mode="margin", **kw)
    o["mq_mfe"] = mq.compute(df.copy(), horizon=H, mode="mfe", cost_frac=a.cost, **kw)
    mae = mq.compute(df.copy(), horizon=H, mode="mae", cost_frac=a.cost, **kw)
    o["mq_mae"], o["mq_mae_neg"] = mae, -mae
    hb = parse_head_bars(a.head_bars)
    hh = lambda name: int(hb.get(name, H))                          # noqa: E731 — горизонт отдельной головы
    o["h_tp"] = mo.compute(df.copy(), horizon=hh("tp"), sl_mult=a.sl, tp_mult=a.tp, cost_frac=a.cost, mode="tp_first", **kw)
    o["h_sl"] = mo.compute(df.copy(), horizon=hh("sl"), sl_mult=a.sl, tp_mult=a.tp, cost_frac=a.cost, mode="sl_first", **kw)
    o["h_slf"] = ms.compute(df.copy(), horizon=hh("sl"), sl_mult=a.sl, mode="sl_first", tp_mult=a.tp, **kw)
    o["h_to"] = mo.compute(df.copy(), horizon=hh("to"), sl_mult=a.sl, tp_mult=a.tp, cost_frac=a.cost, mode="timeout", **kw)
    o["h_r"] = mo.compute(df.copy(), horizon=hh("r"), sl_mult=a.sl, tp_mult=a.tp, cost_frac=a.cost, mode="r", **kw)
    o["h_mfe"] = mq.compute(df.copy(), horizon=hh("mfe"), mode="mfe", cost_frac=a.cost, **kw)
    h_mae = mq.compute(df.copy(), horizon=hh("mae"), mode="mae", cost_frac=a.cost, **kw)
    o["h_mae"], o["h_mae_neg"] = h_mae, -h_mae
    o["rp"] = rp.compute(df.copy(), ema_fast=int(s), ema_slow=int(l), horizon=H)
    o["fe"] = fe.compute(df.copy(), horizon=H)
    o["tb"] = tb.compute(df.copy(), horizon=H, TP_K=a.tp)
    return {key: np.asarray(v, float) for key, v in o.items()}


def engine_ichi(a: argparse.Namespace, df: pd.DataFrame) -> dict[str, np.ndarray]:
    sub, modname, clsname = STRAT[a.family]
    sys.path.insert(0, str(Path(a.root) / sub))
    mod = importlib.import_module(modname)
    cls = getattr(mod, clsname)
    obj = cls.__new__(cls)
    obj.pattern_relax, obj.side_mode = a.relax, a.side_mode
    obj.meta_horizon, obj.mae_horizon, obj.mfe_horizon = a.max_bars, a.mae_bars, a.mae_bars
    obj.sl_atr_mult_val, obj.tp_atr_mult_val = a.sl, a.tp
    obj.label_sl_atr_mult, obj.label_tp_atr_mult = a.sl, a.tp
    obj.mfe_margin_rr, obj.meta_class_mode, obj.use_classifier = None, "m3", True
    gl, gs, _ = obj._gates(df.copy())
    gl, gs = gl.fillna(False).to_numpy(bool), gs.fillna(False).to_numpy(bool)
    out = {"meta_r": np.asarray(obj._meta_outcome_label(df.copy()), float),
           "mae_r": np.asarray(obj._mae_label(df.copy()), float)}
    if hasattr(obj, "_meta_binary_label"):
        out["meta_binary"] = np.asarray(obj._meta_binary_label(df.copy()), float)
    if hasattr(obj, "_mfe_label"):
        out["mfe_r"] = np.asarray(obj._mfe_label(df.copy()), float)
        obj.mfe_margin_rr = 0.5
        out["mfe_r_cap"] = np.asarray(obj._mfe_label(df.copy()), float)
        obj.mfe_margin_rr = None
    for cm in CLASS_MODES[a.family]:
        obj.meta_class_mode = cm
        cl = pd.Series(obj._meta_class_labels(df.copy()))
        pos = {"m3": ("tp", "sl", "timeout"), "binary": ("tp",), "money": ("win",)}[cm]
        for c in pos:
            key = f"cls_{cm}_{c}"
            out[key] = np.where(cl.isna(), np.nan, (cl == c).astype(float))
    if a.family == "ichimoku_eth":        # метки, которые движок считает прямо в set_freqai_targets
        obj.use_classifier, obj.horizon, obj.atr_period = False, a.slope_bars, 14
        obj.primary_target, obj.traj_points, obj.traj_clip = "slope", [], 8.0
        obj.vol_horizon, obj.vol_denom_bars, obj.vol_rank_win = a.slope_bars, 14, 200
        obj.use_regime_target, obj.regime_ema_fast, obj.regime_ema_slow = True, 50, 200
        obj.use_mae_target = obj.use_mfe_target = obj.use_dual_family = obj.meta_binary = False
        obj.meta_horizon_2 = 0
        for vm in ("ratio", "log", "percentile"):
            obj.vol_target_mode = vm
            r = obj.set_freqai_targets(df.copy(), {})
            out[f"vol_ratio_{vm}"] = r["&-vol_ratio"].to_numpy(np.float32).astype(float)
        out["trend_slope"] = r["&-trend_slope"].to_numpy(np.float32).astype(float)
        out["regime"] = r["&-regime"].to_numpy(np.float32).astype(float)
    out["gate_any"] = (gl | gs).astype(float)
    out["_event"] = (gl | gs).astype(float)
    return out


def lab_ichi(a: argparse.Namespace, df: pd.DataFrame) -> dict[str, np.ndarray]:
    sys.path.insert(0, str(ROOT))
    from analytics.target_lab.targets import (atr_ratio as ar, excursion_atr as ex, ichimoku_excursion as ie,
                                              ichimoku_meta_outcome as im, price_trajectory as pt,
                                              regime_persistence as rp)
    gk = dict(relax=a.relax, side_mode=a.side_mode)
    gl, gs = im.gates(df.copy(), **gk)
    o = {"lab_gate": (gl | gs).astype(float)}
    for md, key in (("r", "im"), ("binary", "im_bin"), ("cls_tp", "im_ctp"), ("cls_sl", "im_csl"),
                    ("cls_timeout", "im_cto"), ("money_win", "im_win")):
        o[key] = np.asarray(im.compute(df.copy(), horizon=a.max_bars, sl_mult=a.sl, tp_mult=a.tp, mode=md, **gk), float)
    o["ie_mae"] = np.asarray(ie.compute(df.copy(), horizon=a.mae_bars, sl_mult=a.sl, mode="mae", **gk), float)
    o["ie_mfe"] = np.asarray(ie.compute(df.copy(), horizon=a.mae_bars, sl_mult=a.sl, tp_mult=a.tp, mode="mfe", **gk), float)
    o["ie_mfe_cap"] = np.asarray(ie.compute(df.copy(), horizon=a.mae_bars, sl_mult=a.sl, tp_mult=a.tp, mode="mfe",
                                            mfe_margin_rr=0.5, **gk), float)
    lo = np.asarray(ex.compute(df.copy(), horizon=a.mae_bars, mode="mae", direction="long"), float)
    sh = np.asarray(ex.compute(df.copy(), horizon=a.mae_bars, mode="mae", direction="short"), float)
    o["ex_mae_side_r"] = np.where(gl | ~gs, lo, sh) / a.sl
    N = a.slope_bars
    o["pt_slope"] = np.asarray(pt.compute(df.copy(), horizon=N, mode="slope", normalize=True, atr_method="wilder",
                                          clip_atr=8.0, points="quarters", atr_period=14), np.float32).astype(float)
    for vm, key in (("ratio", "ar_ratio"), ("log", "ar_log"), ("percentile", "ar_pct")):
        o[key] = np.asarray(ar.compute(df.copy(), atr_period=14, horizon=N, mode=vm, rank_win=200), np.float32).astype(float)
    o["rp_ewm"] = np.asarray(rp.compute(df.copy(), ema_fast=50, ema_slow=200, horizon=N, ema_method="ewm"),
                             np.float32).astype(float)
    return o


def verdict(e: np.ndarray, c: np.ndarray, ev: np.ndarray) -> dict:
    from scipy.stats import spearmanr
    m = ev & np.isfinite(e) & np.isfinite(c)
    n_ev = int(ev.sum())
    if m.sum() < 10:
        return {"N": int(m.sum()), "совпало": "—", "max|Δ|": np.nan, "Spearman": np.nan, "NaN≠": "—", "вердикт": "мало данных"}
    d = np.abs(e[m] - c[m])
    nan_mm = int((ev & (np.isfinite(e) != np.isfinite(c))).sum())
    rho = float(spearmanr(e[m], c[m])[0]) if np.nanstd(e[m]) > 0 and np.nanstd(c[m]) > 0 else np.nan
    eq = float((d <= TOL).mean())
    if d.max() <= TOL:
        v = "= бит-в-бит" if nan_mm <= max(3, int(0.01 * n_ev)) else "= (NaN хвоста/прогрева)"
    elif np.isfinite(rho) and rho >= 0.999:
        v = "≈ ранги"
    else:
        v = "≠"
    return {"N": int(m.sum()), "совпало": f"{eq:.1%}", "max|Δ|": round(float(d.max()), 6),
            "Spearman": round(rho, 4) if np.isfinite(rho) else np.nan, "NaN≠": nan_mm, "вердикт": v}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=list(STRAT), required=True)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--tf", required=True)
    ap.add_argument("--cross", default="10/50/ema")
    ap.add_argument("--sl", type=float, default=1.5)
    ap.add_argument("--tp", type=float, default=3.0)
    ap.add_argument("--max-bars", type=int, default=24, help="MACross: max_bars; Ишимоку: meta_horizon")
    ap.add_argument("--label-bars", type=int, default=0)
    ap.add_argument("--head-bars", default="", help="MACross 2h: горизонты отдельных голов, напр. `mae=12,tp=24`")
    ap.add_argument("--mae-bars", type=int, default=12, help="Ишимоку: mae_horizon")
    ap.add_argument("--cost", type=float, default=0.0012)
    ap.add_argument("--slope-bars", type=int, default=24, help="Ишимоку ETH: dt_params.horizon (trend_slope/vol/regime)")
    ap.add_argument("--relax", default="none", help="Ишимоку: pattern_relax (none|cloud|tk|chikou)")
    ap.add_argument("--side-mode", default="both", help="Ишимоку: side_mode (both|long_only|short_only)")
    ap.add_argument("--root", default="/w")
    ap.add_argument("--data-dir", default="/w/data/binance/futures")
    ap.add_argument("--out", default="/w/analytics/runs/label_parity")
    ap.add_argument("--side", choices=["", "engine", "lab"], default="")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.family}_{a.pair.split('/')[0]}_{a.tf}_{a.relax}_{a.side_mode}"
    ichi = a.family.startswith("ichimoku")
    if a.side:
        df = load(a.data_dir, a.pair, a.tf)
        fn = {("engine", False): engine_macross, ("lab", False): lab_macross,
              ("engine", True): engine_ichi, ("lab", True): lab_ichi}[(a.side, ichi)]
        res = fn(a, df)
        pd.DataFrame(res).to_feather(out / f"{tag}_{a.side}.feather")
        print(f"{a.side}: меток {len(res)}, баров {len(df)}")
        return
    for side in ("engine", "lab"):
        r = subprocess.run([sys.executable, str(Path(__file__).resolve())] + sys.argv[1:] + ["--side", side],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(f"СБОЙ стороны {side}:\n{r.stderr[-3000:]}"); sys.exit(2)
    eng = pd.read_feather(out / f"{tag}_engine.feather")
    lab = pd.read_feather(out / f"{tag}_lab.feather")
    ev = eng["_event"].to_numpy(float) > 0.5
    rows = []
    hb_main = parse_head_bars(a.head_bars)
    for lbl, cands in (MAP_ICHI if ichi else MAP_MACROSS).items():
        if lbl in ("tb3", "tb3_signed") and ("tp" in hb_main or "sl" in hb_main):
            continue                                                  # головы tp/sl на своих горизонтах — tb3 не определён
        if lbl not in eng.columns:
            rows.append({"метка движка": lbl, "кандидат Target Lab": "—", "вердикт": "нет в этом движке"}); continue
        e = eng[lbl].to_numpy(float)
        glob_lbl = lbl in ("gate_any", "trend_slope", "regime") or lbl.startswith(("vol_ratio", "cls_", "mae_r", "mfe_r"))
        mask = np.ones_like(ev) if glob_lbl else ev          # метки, определённые на всех барах, — сверка на всех
        if not cands:
            rows.append({"метка движка": lbl, "кандидат Target Lab": "—", "N": int((mask & np.isfinite(e)).sum()), "вердикт": "нет модуля"})
            continue
        for key, desc in cands:
            rows.append({"метка движка": lbl, "кандидат Target Lab": desc, **verdict(e, lab[key].to_numpy(float), mask)})
    rep = pd.DataFrame(rows)
    rep.to_csv(out / f"{tag}_report.csv", index=False)
    print(f"=== {a.family} {a.pair} {a.tf} крест {a.cross} sl {a.sl} tp {a.tp} горизонт {a.max_bars}/{a.label_bars} "
          f"mae {a.mae_bars}: событий {int(ev.sum())} из {len(ev)} баров")
    with pd.option_context("display.width", 250, "display.max_colwidth", 80):
        print(rep.fillna("").to_string(index=False))


if __name__ == "__main__":
    main()
