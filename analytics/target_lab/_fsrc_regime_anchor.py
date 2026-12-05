"""
Ветка FeatureSources: ANCHOR-контроль внутрирежимных кандидатов (дизамбигуация).

Фазовый тест нашёл стабильные (IS↔OOS) фичи в режимах UP/DOWN/SIDE. Но режим определён ПО ЦЕНЕ
(ER+direction), поэтому ценовые фичи (btc_ret/ethbtc/breadth/rel_strength) могут давать IC ТАВТОЛОГИЧЕСКИ.
Контроль: RAW vs PARTIAL (⊥ own ret_{6,24,48}) внутри режима, пулинг 6 пар, OOS. Подлинный сигнал
(особенно positioning: lsr/fund/oi) partial сохраняет; ценовой реверсал/тавтология — коллапс.

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._fsrc_regime_anchor
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from target_lab.core.data import load_feather
from feature_lab.cli import _mix_positioning, _mix_cross_market
from feature_lab.features.positioning import build as pos_build
from feature_lab.features.cross_market import build as xm_build

U = "/home/dev/trade/user-data-ai"
EXT = f"{U}/data/binance/external"
MI = f"{EXT}/market_indices.feather"
PAIRS = ["ETH", "DOT", "BCH", "SOL", "SUI", "XRP"]
H, THR, ER_W, ER_THR = 6, 0.03, 48, 0.30
IS = ("2025-01-01", "2026-01-01")
OOS = ("2026-01-01", "2026-05-28")
EPS = 1e-9


def _regime(close):
    net = (close - close.shift(ER_W)).abs()
    path = close.diff().abs().rolling(ER_W).sum()
    er = net / (path + EPS)
    d = np.sign(close - close.shift(ER_W))
    reg = np.where(er < ER_THR, "SIDE", np.where(d > 0, "UP", "DOWN"))
    reg = pd.Series(reg, index=close.index, dtype=object)
    reg[er.isna() | d.isna()] = None
    return reg


def main():
    frames = []
    for base in PAIRS:
        pair = f"{base}/USDT:USDT"
        df = load_feather(U, "binance", pair, "1h", "futures", "20240101-20260630")
        cfg = {"pair": pair, "userdata_dir": U, "exchange": "binance"}
        _mix_positioning(df, EXT, cfg)
        _mix_cross_market(df, MI, cfg)
        F = pd.concat([pos_build(df).add_prefix("pos__"),
                       xm_build(df).add_prefix("xm__")], axis=1).replace([np.inf, -np.inf], np.nan)
        close = df["close"]
        for w in (6, 24, 48):
            F[f"_a{w}"] = close.pct_change(w)
        F["_reg"] = _regime(close).values
        F["_fwd"] = np.log(close.shift(-H) / close).values
        idx = df.index
        F["_per"] = np.where((idx >= pd.Timestamp(IS[0], tz="UTC")) & (idx < pd.Timestamp(IS[1], tz="UTC")), "IS",
                             np.where((idx >= pd.Timestamp(OOS[0], tz="UTC")) & (idx < pd.Timestamp(OOS[1], tz="UTC")),
                                      "OOS", None))
        frames.append(F)
    P = pd.concat(frames, ignore_index=True)
    feats = [c for c in P.columns if not c.startswith("_")]
    anch = ["_a6", "_a24", "_a48"]

    def raw_ic(sub, c):
        d = sub[[c, "_fwd"]].dropna()
        return float(d[c].rank().corr(d["_fwd"].rank())) if len(d) >= 100 else np.nan

    def part_ic(sub, c):
        d = sub[[c] + anch + ["_fwd"]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(d) < 100:
            return np.nan
        fr = d[c].rank().values
        Ar = d[anch].rank().values
        tr = d["_fwd"].rank().values
        Xm = np.column_stack([np.ones(len(d)), Ar])
        b, *_ = np.linalg.lstsq(Xm, fr, rcond=None)
        return float(np.corrcoef(fr - Xm @ b, tr)[0, 1])

    print(f"\n{'='*88}\nANCHOR-контроль внутри режимов (H={H}, пулинг, OOS ⊥ own ret_6/24/48)\n{'='*88}")
    for reg in ("UP", "DOWN", "SIDE"):
        s_is = P[(P["_reg"] == reg) & (P["_per"] == "IS")]
        s_oos = P[(P["_reg"] == reg) & (P["_per"] == "OOS")]
        # стабильные (знак IS==OOS, |IC|≥THR по raw)
        cand = []
        for c in feats:
            ri, ro = raw_ic(s_is, c), raw_ic(s_oos, c)
            if (not np.isnan(ri) and not np.isnan(ro) and np.sign(ri) == np.sign(ro)
                    and abs(ri) >= THR and abs(ro) >= THR):
                cand.append((c, ro))
        cand.sort(key=lambda x: -abs(x[1]))
        print(f"\n=== {reg} (стабильных raw: {len(cand)}) — RAW→PARTIAL (⊥ own ret) ===")
        survive = []
        for c, ro in cand:
            p = part_ic(s_oos, c)
            keep = (not np.isnan(p) and abs(p) >= THR and np.sign(p) == np.sign(ro))
            kind = "POS" if c.startswith("pos__") else "XM "
            print(f"  [{kind}] {c:26} raw={ro:+.3f}  partial={p:+.3f}  {'✅ выжил' if keep else '✗ коллапс(реверсал/тавтол.)'}")
            if keep:
                survive.append(c)
        print(f"  → выжили ANCHOR: {len(survive)}/{len(cand)}: {', '.join(survive) if survive else '—'}")


if __name__ == "__main__":
    main()
