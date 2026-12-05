"""
Дополнение к `_t4v3_op_feat.py` (бриф MACross2h Tier4 v3 §12, F1–F3): разложение отрицательной связи прогноза с R сделки.

Режим `pr` — скользящее обучение стенда L0 (train 365 д → тест 182 д, purge H + 6, режим events, весь пул 129) для tp24 / rp24 / mae12:
  • нуль для ρ(прогноз, R): те же фолды с перемешанной меткой (10 сидов стенда) → p05 / p95 ρ(прогноз_shuffle, R) по годам и по IS;
  • IC на всех крестах против IC на крестах, ставших сделками базы (эффект отбора «одна позиция»);
  • корреляция прогнозов разных меток между собой (насколько «17 из 22» — независимые наблюдения);
  • ρ(прогноз, NATR) и частная ρ(прогноз, R | NATR);
  • «нагрузки»: по признакам — ρ(прогноз, признак) на сделках года против ρ(признак, R) и ρ(признак, метка) на тех же сделках;
    корреляция профилей = через какие признаки прогноз «смотрит» в сторону, противоположную R.
Режим `nv` (F4b) — пул без блока волатильности (`_block_of` = vol, 13 признаков): скользящее обучение на урезанном пуле и стабильный
  набор F4 на нём (один знак ρ в 2023 и 2024) → IC по годам против пола, ρ(прогноз, R), ρ(прогноз, NATR); набор 2023–2025 для freqtrade.
Запуск — как `_t4v3_op_feat.py` (`--mode pr` / `--mode nv`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/home/dev/trade")

import target_lab._macross_eventlab as st  # noqa: E402
import target_lab._t4v3_op_feat as f  # noqa: E402

YEARS = (2023, 2024, 2025, 2026)
IS_YEARS = (2023, 2024, 2025)


def wf_predict(P: dict, cfg: dict, label: str, cols: list[str]) -> tuple[pd.Series, dict[int, pd.Series]]:
    """Скользящее обучение по фолдам стенда L0 → прогноз seed 42 и прогнозы на перемешанной метке (10 сидов)."""
    X, idx = P["X"][cols], P["X"].index
    y, H = P["labels"][label]
    yv = y.to_numpy(float)
    Xv = X.to_numpy(np.float32)
    Xok = X.notna().all(axis=1).to_numpy()
    is_start = pd.Timestamp(cfg["is_start"], tz="UTC")
    folds = st._folds(idx, H, True, is_start)
    full_mask = (P["d"] != 0).to_numpy()
    preds, sh = [], {s: [] for s in st.SHUFFLE_SEEDS}
    evs = []
    for tr_lo, tr_hi, te_lo, te_hi in folds:
        if te_lo >= P["oos_end"]:
            break
        tr = (idx >= tr_lo) & (idx <= tr_hi) & full_mask & Xok & np.isfinite(yv)
        te = (idx >= te_lo) & (idx < te_hi) & (idx < P["oos_end"]) & full_mask & Xok & np.isfinite(yv)
        if tr.sum() < 40 or te.sum() < 5:
            continue
        preds.append(st._fit_predict(Xv[tr], yv[tr], None, Xv[te], seed=42))
        for s in st.SHUFFLE_SEEDS:
            sh[s].append(st._fit_predict(Xv[tr], yv[tr], None, Xv[te], seed=s, shuffle=True))
        evs.append(idx[te])
    ev = evs[0].append(evs[1:])
    return pd.Series(np.concatenate(preds), index=ev), {s: pd.Series(np.concatenate(v), index=ev) for s, v in sh.items()}


def _rho(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[m], b[m]).correlation) if m.sum() > 8 else float("nan")


def _partial(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    return float(st._partial_spearman(x[m], y[m], z[m])) if m.sum() > 10 else float("nan")


def mode_pr(P: dict, cfg: dict, out: Path) -> None:
    cols = list(P["X"].columns)
    trades = P["trades"]
    T = pd.DatetimeIndex(trades["t"])
    Rv = trades["R"].to_numpy(float)
    yr_t = trades["year"].to_numpy(int)
    natr_t = P["natr"].reindex(T).to_numpy(float)
    Xt = P["X"].loc[T]
    res: dict = {}
    pred_t: dict[str, np.ndarray] = {}
    for label in P["labels"]:
        p, sh = wf_predict(P, cfg, label, cols)
        y = P["labels"][label][0]
        pt = p.reindex(T).to_numpy(float)
        pred_t[label] = pt
        yt = y.reindex(T).to_numpy(float)
        rec: dict = {}
        for key in [str(yr) for yr in YEARS] + ["IS"]:
            if key == "IS":
                mt = np.isin(yr_t, IS_YEARS)
                me = np.isin(p.index.year, IS_YEARS)
            else:
                mt = yr_t == int(key)
                me = np.asarray(p.index.year == int(key))
            null_R = [_rho(sh[s].reindex(T).to_numpy(float)[mt], Rv[mt]) for s in st.SHUFFLE_SEEDS]
            a_all = y.reindex(p.index).to_numpy(float)[me]
            r = {"n_trades": int(np.isfinite(pt[mt]).sum()), "n_cross": int(me.sum()),
                 "rho_pred_R": round(_rho(pt[mt], Rv[mt]), 3),
                 "null_rho_pred_R_p05": round(float(np.nanpercentile(null_R, 5)), 3),
                 "null_rho_pred_R_p95": round(float(np.nanpercentile(null_R, 95)), 3),
                 "IC_all_cross": round(_rho(p.to_numpy(float)[me], a_all), 3),
                 "IC_trades": round(_rho(pt[mt], yt[mt]), 3),
                 "rho_label_R_trades": round(_rho(yt[mt], Rv[mt]), 3),
                 "rho_pred_natr_trades": round(_rho(pt[mt], natr_t[mt]), 3),
                 "rho_natr_R_trades": round(_rho(natr_t[mt], Rv[mt]), 3),
                 "rho_natr_label_trades": round(_rho(natr_t[mt], yt[mt]), 3),
                 "partial_pred_R_given_natr": round(_partial(pt[mt], Rv[mt], natr_t[mt]), 3)}
            if key != "IS":
                # нагрузки прогноза на признаки против связи признаков с R и с меткой (на сделках года)
                Xr = Xt[mt].rank().to_numpy(float)
                ok = np.isfinite(pt[mt])
                load = f._rank_corr(Xr[ok], pd.Series(pt[mt][ok]).rank().to_numpy(float))
                fR = f._rank_corr(Xr, pd.Series(Rv[mt]).rank().to_numpy(float))
                fy = f._rank_corr(Xr, pd.Series(yt[mt]).rank().to_numpy(float))
                r["prof_load_vs_fR"] = round(f._corr_profiles(load, fR), 3)
                r["prof_load_vs_fy"] = round(f._corr_profiles(load, fy), 3)
                r["prof_fy_vs_fR"] = round(f._corr_profiles(fy, fR), 3)
                # признаки, где прогноз «смотрит» против R сильнее всего: |нагрузка| × |ρ(f, R)| при разных знаках
                opp = np.sign(load) != np.sign(fR)
                score = np.abs(load) * np.abs(fR) * opp
                r["top_against_R"] = [f"{cols[j]}(нагр {load[j]:+.2f}, ρR {fR[j]:+.2f}, ρy {fy[j]:+.2f})"
                                      for j in np.argsort(-score)[:6] if score[j] > 0]
                blk = pd.Series([st._block_of(c) for c in cols])
                r["blocks_load_mean_abs"] = pd.Series(np.abs(load)).groupby(blk).mean().round(3).to_dict()
            rec[key] = r
        res[label] = rec
        print(f"PR {label}: " + "; ".join(
            f"{k} ρ(п,R) {v['rho_pred_R']:+.2f} [нуль {v['null_rho_pred_R_p05']:+.2f}…{v['null_rho_pred_R_p95']:+.2f}] "
            f"IC все {v['IC_all_cross']:+.2f} / сделки {v['IC_trades']:+.2f} ρ(у,R) {v['rho_label_R_trades']:+.2f} "
            f"ρ(п,NATR) {v['rho_pred_natr_trades']:+.2f} ρ(п,R|NATR) {v['partial_pred_R_given_natr']:+.2f}"
            + (f" проф нагр~ρR {v['prof_load_vs_fR']:+.2f} нагр~ρy {v['prof_load_vs_fy']:+.2f} ρy~ρR {v['prof_fy_vs_fR']:+.2f}" if k != "IS" else "")
            for k, v in rec.items()), flush=True)
    labs = list(pred_t)
    cm = {f"{a}~{b}": round(_rho(pred_t[a], pred_t[b]), 3) for i, a in enumerate(labs) for b in labs[i + 1:]}
    res["pred_corr_between_labels_trades"] = cm
    print(f"PR корреляция прогнозов меток на сделках: {cm}", flush=True)
    (out / "f3_pr.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))


def mode_nv(P: dict, cfg: dict, out: Path) -> None:
    """F4b: пул без блока волатильности (`_block_of` = vol) — скользящее обучение на всём урезанном пуле и стабильный набор
    (один знак ρ в 2023 и 2024, как F4) на нём; набор для freqtrade (2023–2025) — `<ts>_t4v3_op_<метка>_nv`."""
    from datetime import datetime, timezone
    import target_lab._t4v2_op_l0_screen as l0
    keep = [c for c in P["X"].columns if st._block_of(c) != "vol"]
    P2 = dict(P)
    P2["X"] = P["X"][keep]
    P2["Xok"] = P2["X"].notna().all(axis=1).to_numpy()
    df, d = P["df"], P["d"]
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    res: dict = {"n_pool": len(keep), "dropped": [c for c in P["X"].columns if c not in keep]}
    for label in P["labels"]:
        y, H = P["labels"][label]
        spec = next(s for s in cfg["labels"] if s["name"] == label)
        _, ref, _ = l0.build_label(spec, df, d, float(cfg["frame"]["sl_mult"]))
        rec: dict = {}
        stab, info = f.stable_set(P2, label, (2023, 2024), f.STAB_TOP)
        for vname, cols in (("pool_nv", keep), ("stable_nv", stab)):
            Xs = P["X"][cols]
            m, pred = l0.model_screen(y, ref, H, Xs, Xs.to_numpy(np.float32), Xs.notna().all(axis=1).to_numpy(),
                                      df, (d != 0).to_numpy(), d, "events", cfg)
            mo = l0.money_block(P["trades"].assign(matched=True), y, pred, "high")
            by = m.get("by_year", {})
            above = [yr for yr in ("2023", "2024", "2025", "2026") if yr in by and by[yr]["IC"] > by[yr]["floor"]]
            pt = pred.reindex(pd.DatetimeIndex(P["trades"]["t"])).to_numpy(float)
            natr_t = P["natr"].reindex(pd.DatetimeIndex(P["trades"]["t"])).to_numpy(float)
            rec[vname] = {"n_feat": len(cols), "features": cols if vname == "stable_nv" else None, "wf": m,
                          "money": {k: {kk: vv for kk, vv in v.items() if kk in ("n", "rho_y_R", "rho_p_R", "model_q25_cutR", "sumR")}
                                    for k, v in mo.items()},
                          "rho_pred_natr_trades_IS": round(_rho(pt[np.isin(P["trades"]["year"], IS_YEARS)],
                                                                natr_t[np.isin(P["trades"]["year"], IS_YEARS)]), 3),
                          "years_IC_above_floor": above}
            if vname == "stable_nv":
                rec[vname]["select"] = info
            print(f"F4b {label:6s} {vname:9s} n={len(cols)} WF IC по годам {[(k, v['IC'], v['floor']) for k, v in by.items()]} "
                  f"выше пола {above}; ρ(пред,R) IS {mo.get('IS', {}).get('rho_p_R')}; ρ(пред,NATR) IS {rec[vname]['rho_pred_natr_trades_IS']}",
                  flush=True)
        cols3, info3 = f.stable_set(P2, label, (2023, 2024, 2025), f.STAB_TOP)
        rec["ft_set_2023_2025"] = {"features": cols3, "select": info3}
        dst = Path(cfg["fl_runs"]) / f"{ts}_t4v3_op_{label}_nv"
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "selected_features.yaml").write_text(yaml.safe_dump(
            {"features": cols3, "source": "t4v3 F4b: пул без блока vol; один знак ρ с меткой в 2023, 2024, 2025; min|ρ| ≥ 0.05; дубли |ρ| > 0.9; топ-14",
             "label": label}, allow_unicode=True, sort_keys=False))
        res[label] = rec
    (out / "f4b_nv.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", required=True, choices=["pr", "nv"])
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    P = f.prepare(cfg)
    if args.mode == "pr":
        mode_pr(P, cfg, out)
    elif args.mode == "nv":
        mode_nv(P, cfg, out)


if __name__ == "__main__":
    main()
