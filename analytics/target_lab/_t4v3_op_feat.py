"""
Проверка признаков OP 2h на крестах каркаса EMA 10/40 (бриф MACross2h Tier4 v3 §12: почему прогнозы связаны с R отрицательно).

Стенд — тот же, что скрин L0 v2 (`target_lab._t4v2_op_l0_screen` → `target_lab._macross_eventlab`): пул признаков групп
`ma_geometry`, `ma_geometry_ext`, `ma_cross_context` (129), метки по кресту (вне креста 0.0), модель XGB профиль V2,
пол — p95 |IC| по 10 сидам перемешанной метки, сделки базы «чемпион» по годам (`t4v2r_op_base_<год>`, R = profit_ratio /
(3·ATR14[t] / open_rate)). Стенд и модули меток НЕ меняются — функции импортируются как есть.

Метки (все «больше = лучше»; паритет с движком — журнал v2-0 / v1):
  tp24  — ma_cross_outcome mode=tp_first H24 (голова `&-tp`, носитель A);
  rp24  — ma_cross_path mode=regime_persist H24 (`macross.target` = regime_persist);
  mae12 — −ma_cross_quality mode=mae H12 (голова `&-mae` = −MAE, знак движка).

Режимы:
  f1 — ρ Спирмена каждого признака пула с R сделки и с метками по годам 2023 / 2024 / 2025 / 2026 (янв–сен); смена знака
       (|ρ| ≥ 0.10 в обоих годах, знаки разные), корреляция профилей ρ между годами; нуль — перестановки метки внутри года;
       сводка по блокам признаков (`_block_of` стенда) и связь признаков с NATR.
  f2 — сдвиг распределений признаков (PSI по 10 квантилям года-опоры, KS) год к году, на всех барах и на крестах; безразмерность:
       ρ(признак, log close) и отношение медиан по годам; список недо-нормированных.
  f3 — матрица «учим на годе X — проверяем на годе Y»: IC (прогноз, метка), пол, ρ (прогноз, R сделки), ρ (прогноз, NATR).
  f4 — стабильный набор: один знак ρ с меткой в 2023 и 2024 (отбор только на 2023–2024) → проверка 2025 и 2026
       (скользящее обучение стенда L0 + прямое 2023–2024 → 2025, 2023–2025 → 2026); затем тот же отбор на 2023–2025 для freqtrade
       (`selected_features.yaml` в каталоге лаборатории `analytics/runs/feature_lab/<ts>_t4v3_op_<метка>_stab`).

Запуск (VPS-2, docker, env MA_CROSS_PRIMARY=10/40/ema, cwd = analytics):
  python -m target_lab._t4v3_op_feat --config target_lab/configs/t4v3_op_feat.yaml --mode f1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import ks_2samp, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/home/dev/trade")

import target_lab._macross_eventlab as st  # noqa: E402
import target_lab._t4v2_op_l0_screen as l0  # noqa: E402
from feature_lab.core.pipeline import build_all_groups  # noqa: E402
from analytics.signals._ma_cross_core import atr as ma_atr, cross_dir, primary_params  # noqa: E402

YEARS = (2023, 2024, 2025, 2026)
IS_YEARS = (2023, 2024, 2025)
RHO_MIN = 0.10          # порог «заметной» связи для смены знака (как FEAT_RHO_MIN стенда L0)
N_PERM = 200            # перестановок метки внутри года (нуль F1)
STAB_RHO_MIN = 0.05     # F4: минимум |ρ| в каждом году отбора
STAB_TOP = 14           # F4: ёмкость набора (как final_top_n лабораторий t4_op_*)
STAB_CORR = 0.90        # F4: порог дублей |ρ| между признаками (как corr_threshold лабораторий)


# ─────────────────────────────────────────────────────────────────────────────
# Общая подготовка
# ─────────────────────────────────────────────────────────────────────────────
def prepare(cfg: dict) -> dict:
    """Данные, крест, пул признаков, метки, сделки базы, NATR — один раз на все режимы."""
    env = os.environ.get("MA_CROSS_PRIMARY", "")
    if env.strip() != cfg["ma_cross_primary"]:
        raise SystemExit(f"MA_CROSS_PRIMARY={env!r} ≠ конфиг {cfg['ma_cross_primary']!r}")
    df = pd.read_feather(cfg["data"]).set_index("date")
    df = df[~df.index.duplicated(keep="first")].sort_index()
    sp, lp, kd = primary_params()
    d = cross_dir(df, sp, lp, kd).astype(float)
    oos_end = pd.Timestamp(cfg["oos_ref_end"], tz="UTC")
    X, _ = build_all_groups(df, cfg["groups"])
    X = X.astype("float32")
    Xok = X.notna().all(axis=1).to_numpy()
    mask = (d != 0).to_numpy() & np.asarray(df.index < oos_end)
    labels: dict[str, tuple[pd.Series, int]] = {}
    for spec in cfg["labels"]:
        y, _, H = l0.build_label(spec, df, d, float(cfg["frame"]["sl_mult"]))
        if spec.get("negate"):
            y = -y
        labels[spec["name"]] = (y.astype(float), H)
    trades = l0.load_trades(cfg, df, d)
    trades = trades[trades["matched"] & trades["R"].notna()].copy()
    natr = (ma_atr(df) / df["close"]).astype(float)
    print(f"Данные {df.index.min()} … {df.index.max()}; крест {sp}/{lp}/{kd}; признаков {X.shape[1]}; "
          f"крестов до {oos_end.date()}: {int(mask.sum())}", flush=True)
    for yr in YEARS:
        print(f"  крестов {yr}: {int((mask & (df.index.year == yr)).sum())}, с полными признаками "
              f"{int((mask & Xok & (df.index.year == yr)).sum())}; сделок {int((trades['year'] == yr).sum())}")
    return {"df": df, "d": d, "X": X, "Xok": Xok, "mask": mask, "labels": labels, "trades": trades,
            "natr": natr, "oos_end": oos_end}


def _rank_corr(Xr: np.ndarray, yr: np.ndarray) -> np.ndarray:
    """Spearman каждого столбца рангов Xr с рангами yr (векторно)."""
    return l0._rank_corr_matrix(Xr, yr)


def year_sel(P: dict, yr: int, label: str | None) -> np.ndarray:
    """Кресты года с полными признаками (и конечной меткой, если задана)."""
    idx = P["X"].index
    sel = P["mask"] & P["Xok"] & np.asarray(idx.year == yr)
    if label is not None:
        sel = sel & np.isfinite(P["labels"][label][0].to_numpy(float))
    return sel


def rho_profile(P: dict, target: str, yr: int) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """ρ всех признаков с целью (метка на крестах года или R сделок года) + ранги для перестановок."""
    X = P["X"]
    if target == "R":
        tr = P["trades"][P["trades"]["year"] == yr]
        t_idx = pd.DatetimeIndex(tr["t"])
        ok = P["Xok"][X.index.get_indexer(t_idx)]
        Xs = X.loc[t_idx[ok]]
        yv = tr["R"].to_numpy(float)[ok]
    else:
        sel = year_sel(P, yr, target)
        Xs = X[sel]
        yv = P["labels"][target][0].to_numpy(float)[sel]
    Xr = Xs.rank().to_numpy(float)
    yr_ = pd.Series(yv).rank().to_numpy(float)
    return _rank_corr(Xr, yr_), (Xr, yr_)


def _corr_profiles(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[m], b[m]).correlation) if m.sum() > 10 else float("nan")


# ─────────────────────────────────────────────────────────────────────────────
# F1 — устойчивость признаков по годам
# ─────────────────────────────────────────────────────────────────────────────
PAIRS = [(2023, 2024), (2024, 2025), (2023, 2025), (2025, 2026), (2024, 2026)]


def mode_f1(P: dict, out: Path) -> None:
    X = P["X"]
    cols = list(X.columns)
    blocks = [st._block_of(c) for c in cols]
    rng = np.random.default_rng(7)
    res: dict = {"targets": {}}
    rho_tab = pd.DataFrame(index=cols)
    rho_tab["block"] = blocks
    for target in ["R"] + list(P["labels"]):
        prof, ranks = {}, {}
        for yr in YEARS:
            r, rk = rho_profile(P, target, yr)
            prof[yr], ranks[yr] = r, rk
            rho_tab[f"{target}_{yr}"] = np.round(r, 4)
        # нуль: перестановка цели внутри каждого года (признаки и их связи между собой сохраняются)
        null_prof = []
        for _ in range(N_PERM):
            null_prof.append({yr: _rank_corr(ranks[yr][0], rng.permutation(ranks[yr][1])) for yr in YEARS})
        rec: dict = {"n": {str(yr): int(len(ranks[yr][1])) for yr in YEARS}, "pairs": {}}
        for a, b in PAIRS:
            ra, rb = prof[a], prof[b]
            flip = (np.abs(ra) >= RHO_MIN) & (np.abs(rb) >= RHO_MIN) & (np.sign(ra) != np.sign(rb))
            keep = (np.abs(ra) >= RHO_MIN) & (np.abs(rb) >= RHO_MIN) & (np.sign(ra) == np.sign(rb))
            nf = [int(((np.abs(z[a]) >= RHO_MIN) & (np.abs(z[b]) >= RHO_MIN) & (np.sign(z[a]) != np.sign(z[b]))).sum())
                  for z in null_prof]
            nk = [int(((np.abs(z[a]) >= RHO_MIN) & (np.abs(z[b]) >= RHO_MIN) & (np.sign(z[a]) == np.sign(z[b]))).sum())
                  for z in null_prof]
            cp = _corr_profiles(ra, rb)
            ncp = [_corr_profiles(z[a], z[b]) for z in null_prof]
            # блоки со сменой знака: средний ρ блока в обоих годах и число «перевёрнутых» признаков
            by_blk = {}
            for blk in sorted(set(blocks)):
                m = np.array([bb == blk for bb in blocks])
                by_blk[blk] = {"n": int(m.sum()), "flip": int(flip[m].sum()), "keep": int(keep[m].sum()),
                               "mean_a": round(float(np.nanmean(ra[m])), 3), "mean_b": round(float(np.nanmean(rb[m])), 3)}
            rec["pairs"][f"{a}-{b}"] = {
                "flip": int(flip.sum()), "flip_null_mean": round(float(np.mean(nf)), 2),
                "flip_null_p95": float(np.percentile(nf, 95)), "flip_p": round(float(np.mean(np.array(nf) >= flip.sum())), 3),
                "keep": int(keep.sum()), "keep_null_mean": round(float(np.mean(nk)), 2),
                "keep_null_p95": float(np.percentile(nk, 95)),
                "profile_corr": round(cp, 3), "profile_null_p05": round(float(np.nanpercentile(ncp, 5)), 3),
                "profile_null_p95": round(float(np.nanpercentile(ncp, 95)), 3),
                "profile_p_low": round(float(np.mean(np.array(ncp) <= cp)), 3), "blocks": by_blk,
                "top_flip": [f"{cols[j]}({ra[j]:+.2f}→{rb[j]:+.2f})" for j in np.argsort(-np.minimum(np.abs(ra), np.abs(rb)) * flip)[:8] if flip[j]],
            }
        rec["max_abs_by_year"] = {str(yr): round(float(np.nanmax(np.abs(prof[yr]))), 3) for yr in YEARS}
        rec["n_abs_ge_min"] = {str(yr): int((np.abs(prof[yr]) >= RHO_MIN).sum()) for yr in YEARS}
        rec["n_abs_ge_min_null_p95"] = {str(yr): float(np.percentile([(np.abs(z[yr]) >= RHO_MIN).sum() for z in null_prof], 95))
                                        for yr in YEARS}
        res["targets"][target] = rec
        print(f"F1 {target}: " + "; ".join(f"{k} перевёрнуто {v['flip']} (нуль {v['flip_null_mean']}/p95 {v['flip_null_p95']}) "
                                          f"профиль ρ {v['profile_corr']:+.2f} [{v['profile_null_p05']:+.2f}…{v['profile_null_p95']:+.2f}]"
                                          for k, v in rec["pairs"].items()), flush=True)
    # связь меток / R с NATR по годам и признаков с NATR (что из пула — «волатильность в другой одёжке»)
    natr_rec = {}
    for target in ["R"] + list(P["labels"]):
        row = {}
        for yr in YEARS:
            if target == "R":
                tr = P["trades"][P["trades"]["year"] == yr]
                row[str(yr)] = round(float(spearmanr(P["natr"].reindex(pd.DatetimeIndex(tr["t"])), tr["R"]).correlation), 3)
            else:
                sel = year_sel(P, yr, target)
                row[str(yr)] = round(float(spearmanr(P["natr"].to_numpy(float)[sel],
                                                     P["labels"][target][0].to_numpy(float)[sel]).correlation), 3)
        natr_rec[target] = row
    res["natr_vs_target"] = natr_rec
    sel_all = P["mask"] & P["Xok"] & np.asarray(X.index < P["oos_end"])
    Xr = X[sel_all].rank().to_numpy(float)
    nr = pd.Series(P["natr"].to_numpy(float)[sel_all]).rank().to_numpy(float)
    rho_tab["natr_all"] = np.round(_rank_corr(Xr, nr), 4)
    print(f"F1 NATR ↔ цель по годам: {natr_rec}", flush=True)
    rho_tab.to_csv(out / "f1_rho_by_year.csv")
    (out / "f1.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))


# ─────────────────────────────────────────────────────────────────────────────
# F2 — сдвиг распределений и безразмерность
# ─────────────────────────────────────────────────────────────────────────────
def _psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if len(ref) < 20 or len(cur) < 20:
        return float("nan")
    qs = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(qs) < 3:
        return float("nan")
    qs[0], qs[-1] = -np.inf, np.inf
    pr = np.histogram(ref, qs)[0] / len(ref)
    pc = np.histogram(cur, qs)[0] / len(cur)
    pr, pc = np.clip(pr, 1e-4, None), np.clip(pc, 1e-4, None)
    return float(((pc - pr) * np.log(pc / pr)).sum())


def selected_sets(cfg: dict) -> dict[str, list[str]]:
    """Последние наборы лабораторий OP (`analytics/runs/feature_lab/*_t4_op_<метка>/selected_features.yaml`)."""
    root = Path(cfg["fl_runs"])
    out: dict[str, list[str]] = {}
    for name in cfg["fl_sets"]:
        cand = sorted(root.glob(f"*_{name}"))
        for r in reversed(cand):
            pth = r / "selected_features.yaml"
            if pth.exists():
                feats = yaml.safe_load(pth.read_text()).get("features") or []
                if feats:
                    out[name] = list(feats)
                    break
    return out


def mode_f2(P: dict, cfg: dict, out: Path) -> None:
    X, df = P["X"], P["df"]
    sets = selected_sets(cfg)
    union = sorted({f for v in sets.values() for f in v})
    miss = [f for f in union if f not in X.columns]
    print(f"F2: наборов {len(sets)} ({', '.join(f'{k}:{len(v)}' for k, v in sets.items())}); объединение {len(union)}; "
          f"нет в пуле {miss}", flush=True)
    idx = X.index
    in_win = np.asarray((idx >= pd.Timestamp("2023-01-01", tz="UTC")) & (idx < P["oos_end"]))
    logc = np.log(df["close"].to_numpy(float))
    rows = []
    for c in X.columns:
        v = X[c].to_numpy(float)
        rec = {"feature": c, "block": st._block_of(c), "in_sets": ",".join(k for k, s in sets.items() if c in s)}
        m = in_win & np.isfinite(v)
        rec["rho_logclose"] = round(float(spearmanr(v[m], logc[m]).correlation), 3) if m.sum() > 100 else np.nan
        rec["rho_natr"] = round(float(spearmanr(v[m], P["natr"].to_numpy(float)[m]).correlation), 3) if m.sum() > 100 else np.nan
        for yr in YEARS:
            s = np.asarray(idx.year == yr) & in_win & np.isfinite(v)
            rec[f"med_{yr}"] = float(np.median(v[s])) if s.sum() else np.nan
            rec[f"iqr_{yr}"] = float(np.subtract(*np.percentile(v[s], [75, 25]))) if s.sum() else np.nan
        for a, b in [(2023, 2024), (2024, 2025), (2025, 2026), (2023, 2026)]:
            sa = np.asarray(idx.year == a) & in_win
            sb = np.asarray(idx.year == b) & in_win
            rec[f"psi_all_{a}_{b}"] = round(_psi(v[sa], v[sb]), 4)
            ca, cb = sa & P["mask"], sb & P["mask"]
            rec[f"psi_cross_{a}_{b}"] = round(_psi(v[ca], v[cb]), 4)
            va, vb = v[sa][np.isfinite(v[sa])], v[sb][np.isfinite(v[sb])]
            rec[f"ks_all_{a}_{b}"] = round(float(ks_2samp(va, vb).statistic), 4) if len(va) > 20 and len(vb) > 20 else np.nan
        rows.append(rec)
    T = pd.DataFrame(rows).set_index("feature")
    psi_cols = [c for c in T.columns if c.startswith("psi_all_")]
    T["psi_all_max"] = T[psi_cols].max(axis=1)
    # недо-нормированный: заметная связь с уровнем цены (|ρ(log close)| ≥ 0.5) и сильный сдвиг (PSI > 0.25 хотя бы в одной паре лет)
    T["under_norm"] = (T["rho_logclose"].abs() >= 0.5) & (T["psi_all_max"] > 0.25)
    T.to_csv(out / "f2_drift.csv")
    sub = T.loc[[f for f in union if f in T.index]]
    summ = {"sets": {k: len(v) for k, v in sets.items()}, "union": len(union),
            "pool_psi_gt_025": int((T["psi_all_max"] > 0.25).sum()), "pool_psi_gt_010": int((T["psi_all_max"] > 0.10).sum()),
            "pool_under_norm": T.index[T["under_norm"]].tolist(),
            "sets_psi_gt_025": sub.index[sub["psi_all_max"] > 0.25].tolist(),
            "sets_under_norm": sub.index[sub["under_norm"]].tolist(),
            "sets_abs_rho_logclose_ge_05": sub.index[sub["rho_logclose"].abs() >= 0.5].tolist(),
            "by_block_psi_max_median": T.groupby("block")["psi_all_max"].median().round(3).to_dict(),
            "top_psi": T["psi_all_max"].sort_values(ascending=False).head(15).round(3).to_dict(),
            "top_rho_logclose": T["rho_logclose"].abs().sort_values(ascending=False).head(15).round(3).to_dict()}
    (out / "f2.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
    (out / "f2_sets.json").write_text(json.dumps(sets, ensure_ascii=False, indent=1))
    print(f"F2: PSI > 0.25 в пуле {summ['pool_psi_gt_025']}/{len(T)}, в наборах {len(summ['sets_psi_gt_025'])}/{len(union)}; "
          f"недо-нормированных (|ρ log close| ≥ 0.5 и PSI > 0.25): пул {len(summ['pool_under_norm'])}, наборы {summ['sets_under_norm']}",
          flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# F3 — учим на годе X, проверяем на годе Y
# ─────────────────────────────────────────────────────────────────────────────
F3_SPLITS = [((2023,), 2024), ((2024,), 2023), ((2024,), 2025), ((2025,), 2024),
             ((2023, 2024), 2025), ((2023, 2024, 2025), 2026)]


def fit_eval(P: dict, label: str, cols: list[str], train_years: tuple[int, ...], test_year: int) -> dict:
    """Обучение на крестах лет train_years (purge H + 6 баров у границ теста) → тест на крестах test_year."""
    X, idx = P["X"], P["X"].index
    y, H = P["labels"][label]
    yv = y.to_numpy(float)
    te = year_sel(P, test_year, label)
    tr = np.zeros(len(idx), dtype=bool)
    for yr in train_years:
        tr |= year_sel(P, yr, label)
    # purge: бары train ближе H + 6 баров к тестовому окну (с обеих сторон)
    te_pos = np.flatnonzero(np.asarray(idx.year == test_year))
    lo, hi = te_pos.min(), te_pos.max()
    pos = np.arange(len(idx))
    purge = H + st.EMBARGO_BARS
    tr &= ~((pos >= lo - purge) & (pos <= hi + purge))
    Xv = X[cols].to_numpy(np.float32)
    p = st._fit_predict(Xv[tr], yv[tr], None, Xv[te], seed=42)
    a = yv[te]
    ic = float(spearmanr(p, a).correlation)
    sh = [abs(float(spearmanr(st._fit_predict(Xv[tr], yv[tr], None, Xv[te], seed=s, shuffle=True), a).correlation))
          for s in st.SHUFFLE_SEEDS]
    floor = float(np.percentile(sh, 95))
    ps = pd.Series(p, index=idx[te])
    tr_ = P["trades"][P["trades"]["year"] == test_year]
    pr = ps.reindex(pd.DatetimeIndex(tr_["t"])).to_numpy(float)
    okr = np.isfinite(pr)
    rho_R = float(spearmanr(pr[okr], tr_["R"].to_numpy(float)[okr]).correlation) if okr.sum() > 8 else float("nan")
    rho_natr = float(spearmanr(p, P["natr"].to_numpy(float)[te]).correlation)
    # тот же train → IC на самом train (насколько модель «выучила» связи года X)
    p_in = st._fit_predict(Xv[tr], yv[tr], None, Xv[tr], seed=42)
    return {"train": "+".join(map(str, train_years)), "test": test_year, "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "IC": round(ic, 3), "floor": round(floor, 3), "ratio": round(ic / floor, 2) if floor else None,
            "n_trades": int(okr.sum()), "rho_pred_R": round(rho_R, 3), "rho_pred_natr": round(rho_natr, 3),
            "IC_train_fit": round(float(spearmanr(p_in, yv[tr]).correlation), 3)}


def mode_f3(P: dict, cfg: dict, out: Path) -> None:
    sets = selected_sets(cfg)
    res = []
    for label in P["labels"]:
        variants = {"pool": list(P["X"].columns)}
        fl = cfg.get("label_fl_set", {}).get(label)
        if fl and fl in sets:
            variants[f"fl:{fl}"] = [c for c in sets[fl] if c in P["X"].columns]
        for vname, cols in variants.items():
            for trn, tst in F3_SPLITS:
                r = fit_eval(P, label, cols, trn, tst)
                r.update({"label": label, "features": vname, "n_feat": len(cols)})
                res.append(r)
                print(f"F3 {label:6s} {vname:16s} {r['train']:>14s} → {tst}: IC {r['IC']:+.3f} (пол {r['floor']:.3f}) "
                      f"ρ(пред,R) {r['rho_pred_R']:+.3f} ρ(пред,NATR) {r['rho_pred_natr']:+.3f} IC_fit {r['IC_train_fit']:+.2f}",
                      flush=True)
    pd.DataFrame(res).to_csv(out / "f3_matrix.csv", index=False)


# ─────────────────────────────────────────────────────────────────────────────
# F4 — стабильный набор
# ─────────────────────────────────────────────────────────────────────────────
def stable_set(P: dict, label: str, years: tuple[int, ...], top: int | None) -> tuple[list[str], dict]:
    """Признаки с одним знаком ρ с меткой во всех `years` и min|ρ| ≥ STAB_RHO_MIN; дубли |ρ| > STAB_CORR убираются."""
    X = P["X"]
    R = np.vstack([rho_profile(P, label, yr)[0] for yr in years])
    same = (np.abs(np.sign(R).sum(axis=0)) == len(years)) & (np.abs(R).min(axis=0) >= STAB_RHO_MIN)
    score = np.where(same, np.abs(R).min(axis=0), -1.0)
    order = [j for j in np.argsort(-score) if same[j]]
    sel_rows = np.zeros(len(X), dtype=bool)
    for yr in years:
        sel_rows |= year_sel(P, yr, label)
    C = X[sel_rows].rank().corr().abs()
    chosen: list[str] = []
    for j in order:
        c = X.columns[j]
        if all(C.loc[c, k] <= STAB_CORR for k in chosen):
            chosen.append(c)
        if top and len(chosen) >= top:
            break
    info = {"n_same_sign_any": int((np.abs(np.sign(R).sum(axis=0)) == len(years)).sum()), "n_same_sign_min": int(same.sum()),
            "chosen": {c: [round(float(v), 3) for v in R[:, list(X.columns).index(c)]] for c in chosen}}
    return chosen, info


def mode_f4(P: dict, cfg: dict, out: Path) -> None:
    res: dict = {}
    fl_root = Path(cfg["fl_runs"])
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    df, d = P["df"], P["d"]
    mask = P["mask"]
    for label in P["labels"]:
        y, H = P["labels"][label]
        rec: dict = {}
        for vname, top in (("compact", STAB_TOP), ("all", None)):
            cols, info = stable_set(P, label, (2023, 2024), top)
            r: dict = {"n_feat": len(cols), "select": info}
            if len(cols) >= 2:
                # скользящее обучение стенда L0 (train 365 д → тест 182 д) на стабильном наборе
                Xs = P["X"][cols]
                spec = next(s for s in cfg["labels"] if s["name"] == label)
                _, ref, _ = l0.build_label(spec, df, d, float(cfg["frame"]["sl_mult"]))
                if spec.get("negate"):
                    ref = -ref
                m, pred = l0.model_screen(y, ref, H, Xs, Xs.to_numpy(np.float32), Xs.notna().all(axis=1).to_numpy(),
                                          df, (d != 0).to_numpy(), d, "events", cfg)
                r["wf"] = m
                mo = l0.money_block(P["trades"].assign(matched=True), y, pred, "high")
                r["money"] = {k: {kk: vv for kk, vv in v.items() if kk in ("n", "rho_y_R", "rho_p_R", "model_q25_cutR", "sumR")}
                              for k, v in mo.items()}
                r["direct"] = [fit_eval(P, label, cols, (2023, 2024), 2025), fit_eval(P, label, cols, (2023, 2024, 2025), 2026)]
                by = m.get("by_year", {})
                above = [yr for yr in ("2023", "2024", "2025", "2026") if yr in by and by[yr]["IC"] > by[yr]["floor"]]
                r["years_IC_above_floor"] = above
                print(f"F4 {label:6s} {vname:8s} n={len(cols)} WF IC по годам "
                      f"{[(k, v['IC'], v['floor']) for k, v in by.items()]} выше пола {above}; "
                      f"прямое 23-24→25 IC {r['direct'][0]['IC']:+.3f} (пол {r['direct'][0]['floor']:.3f}) ρR {r['direct'][0]['rho_pred_R']:+.3f}; "
                      f"23-25→26 IC {r['direct'][1]['IC']:+.3f} (пол {r['direct'][1]['floor']:.3f}) ρR {r['direct'][1]['rho_pred_R']:+.3f}",
                      flush=True)
            rec[vname] = r
        # тот же отбор на 2023–2025 — набор для freqtrade (ёмкость 14)
        cols3, info3 = stable_set(P, label, (2023, 2024, 2025), STAB_TOP)
        rec["ft_set_2023_2025"] = {"features": cols3, "select": info3}
        name = cfg["ft_set_names"][label]
        dst = fl_root / f"{ts}_{name}"
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "selected_features.yaml").write_text(yaml.safe_dump(
            {"features": cols3, "source": "t4v3 F4: один знак ρ с меткой в 2023, 2024, 2025; min|ρ| ≥ 0.05; дубли |ρ| > 0.9; топ-14",
             "label": label}, allow_unicode=True, sort_keys=False))
        print(f"F4 {label}: набор для freqtrade (2023–2025) {len(cols3)} → {dst}", flush=True)
        res[label] = rec
    (out / "f4.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", required=True, choices=["f1", "f2", "f3", "f4", "all"])
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    P = prepare(cfg)
    modes = ["f1", "f2", "f3", "f4"] if args.mode == "all" else [args.mode]
    for m in modes:
        t0 = datetime.now(timezone.utc)
        if m == "f1":
            mode_f1(P, out)
        elif m == "f2":
            mode_f2(P, cfg, out)
        elif m == "f3":
            mode_f3(P, cfg, out)
        elif m == "f4":
            mode_f4(P, cfg, out)
        print(f"== {m} готово за {(datetime.now(timezone.utc) - t0).total_seconds():.0f} с", flush=True)


if __name__ == "__main__":
    main()
