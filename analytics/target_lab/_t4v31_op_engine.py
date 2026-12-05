"""
Пересчёт проверок признаков OP 2h в РЕЖИМЕ ОБУЧЕНИЯ ДВИЖКА (бриф MACross2h Tier4 v3.1 §13).

Зачем. Офлайн-стенд v2 L0 и v3 F3 / F4 (`_t4v2_op_l0_screen`, `_t4v3_op_feat` → `_macross_eventlab`) учился в режиме `events`: только бары
крестов (122–134 в год), без весов, профиль XGB V2 (500 / 0.04 / 5, mcw 0.7 % N), тест 182 дн. Движок (`XGBoostMultiMACross` +
`BaseRegressionModel.train` FreqAI 2026.8, конфиг `t4v2a_op_mae12`) учится иначе — здесь он повторён по шагам:
  1. окно обучения — все бары [T − 365 дн, T) (`train_period_days 365`), метка вне креста 0.0; строки с NaN в любом признаке пула или
     в метке выбрасываются (`filter_features`); переобучение каждые 30 дн (`backtest_period_days 30`), первое окно T = 2023-07-01
     (`sub-train-OP_1688169600`), прогноз на [T, T + 30 дн);
  2. `test_size 0.15, shuffle false`: последние 15 % строк окна — только eval_set (ранней остановки нет), модель учится на первых 85 %;
  3. пайплайн признаков: VarianceThreshold(0) → MinMaxScaler(−1, 1) по train-части; метка — MinMaxScaler(−1, 1) по train-части,
     прогноз — обратное преобразование;
  4. вес строки ×30 на барах креста (`macross_sample_weight_multiplier`, маркер `%-ma_cross_mark`), иначе 1;
  5. XGBRegressor 400 / 0.02 / 6 / mcw 10, subsample 0.7, colsample 0.7, gamma 0, alpha 0.5, lambda 2.0, hist, n_jobs 2, seed 42;
  6. признаки головы — список `macross_head_cols` в порядке конфига (порядок важен для colsample); без списка — весь X движка =
     пул 129 + `ma_cross_mark` (последним, как в `feature_engineering_standard`).
Код `_macross_eventlab` (профиль V2) и `_t4v3_op_feat` не меняется — функции импортируются.

Пол — p95 |IC| по 10 сидам стенда; перемешивание метки — ВНУТРИ баров креста train-части (вне креста метка 0 сохраняется: структура
allbars та же, связь признаков с меткой на крестах разрушена).

Режимы:
  r0  — контроль выравнивания: walk-forward движка (seed 42) для голов `t4v2a_op_mae12` / `t4v2a_op_mae36` на их `macross_head_cols`
        → ρ Спирмена с прогнозом движка (`models/<id>/backtesting_predictions`) на общих крестах по годам; контраст — прогноз стенда
        events V2 (как v3 `pr`) против того же прогноза движка. Порог брифа: ρ ≥ 0.9 на крестах 2024.
  f3e — F3′: матрица «учим на годе X → проверяем на годе Y» (как F3 v3: те же 6 пар, purge H + 6 у границ теста) в режиме движка
        (все бары лет X, вес ×30, XGB движка, MinMax; без отсечения 15 % — единица обучения здесь год); IC, пол, ρ(прогноз, R),
        ρ(прогноз, NATR), IC на крестах train. Признаки — пул 129 + метка креста и набор лаборатории своей метки.
  wfe — walk-forward движка (40 окон × 30 дн, 10 сидов пола) на пуле и наборе лаборатории: IC по годам против пола, ρ(прогноз, R)
        и ρ(прогноз, NATR) по годам — аналог скрина L0 / v3 `pr` в режиме движка.
  f4e — F4′: стабильные наборы F4 v3 (отбор по ρ признак ↔ метка на 2023–2024 от режима модели не зависит; списки из `f4.json` v3)
        → walk-forward движка по годам против пола + прямое 2023–2024 → 2025, 2023–2025 → 2026 в режиме движка.

Запуск (VPS-2, docker, env MA_CROSS_PRIMARY=10/40/ema, cwd = analytics; каталог моделей смонтирован в /m только на чтение):
  python -m target_lab._t4v31_op_engine --config target_lab/configs/t4v31_op_engine.yaml --mode r0
  python -m target_lab._t4v31_op_engine --config target_lab/configs/t4v31_op_engine.yaml --mode f3e,wfe,f4e --labels tp24
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/home/dev/trade")

import target_lab._macross_eventlab as st  # noqa: E402
import target_lab._t4v2_op_l0_screen as l0  # noqa: E402
import target_lab._t4v3_op_feat as f  # noqa: E402
from feature_lab.core.pipeline import build_all_groups  # noqa: E402

# Профиль «движок» (конфиг t4v2a_op_* / эталоны эшелонов 2–3) — отдельно от профиля V2 стенда
ENGINE_PARAMS: dict = dict(n_estimators=400, learning_rate=0.02, max_depth=6, min_child_weight=10, subsample=0.7,
                           colsample_bytree=0.7, gamma=0, reg_alpha=0.5, reg_lambda=2.0, tree_method="hist",
                           n_jobs=2, verbosity=0)
SW_MULT = 30.0                                     # macross_sample_weight_multiplier
TEST_SIZE = 0.15                                   # data_split_parameters.test_size (shuffle false)
TRAIN_DAYS = 365                                   # train_period_days
RETRAIN_DAYS = 30                                  # backtest_period_days
ANCHOR = pd.Timestamp("2023-07-01", tz="UTC")      # первое окно движка (sub-train-OP_1688169600)
MARK = "ma_cross_mark"
YEARS = (2023, 2024, 2025, 2026)
IS_YEARS = (2023, 2024, 2025)
SUFFIX = ""                                        # v3.2: суффикс файлов выхода узла модели (`--node`), пусто — опора
# v3.2 блок H (бриф §14.2): узлы «жёсткой» модели — меняются только эти параметры XGB, остальное — как движок
NODES: dict[str, dict] = {
    "n400_d6_m10": {},                                                                   # опора (= движок)
    "n100_d3_m50": dict(n_estimators=100, max_depth=3, min_child_weight=50, learning_rate=0.05),
    "n100_d6_m10": dict(n_estimators=100, max_depth=6, min_child_weight=10, learning_rate=0.05),
    "n400_d3_m50": dict(n_estimators=400, max_depth=3, min_child_weight=50),
    "n400_d3_m10": dict(n_estimators=400, max_depth=3, min_child_weight=10),
}


# ─────────────────────────────────────────────────────────────────────────────
# Подготовка и модель
# ─────────────────────────────────────────────────────────────────────────────
def prepare(cfg: dict) -> dict:
    """Подготовка `_t4v3_op_feat.prepare` + пул в float64 (как датафрейм движка) и маркер креста по всей истории."""
    P = f.prepare(cfg)
    X64, _ = build_all_groups(P["df"], cfg["groups"])
    if list(X64.columns) != list(P["X"].columns):
        raise SystemExit("пул float64 не совпал по колонкам с пулом стенда")
    P["X"] = X64.astype(float)
    P["cross"] = (P["d"] != 0).to_numpy()
    P["Xpool"] = P["X"].assign(**{MARK: P["cross"].astype(float)})   # X движка без macross_head_cols
    return P


def fit_engine(Xtr: np.ndarray, ytr: np.ndarray, mtr: np.ndarray, Xte: np.ndarray, seed: int, shuffle: bool = False,
               split: bool = True, Xin: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Одно обучение «как движок»: (отсечение 15 % хвоста) → перемешивание метки внутри крестов (для пола) → VarianceThreshold →
    MinMax признаков и метки по train-части → вес ×30 на крестах → XGB движка → прогноз в шкале метки.
    """
    n = len(ytr)
    if split:
        n_te = int(np.ceil(TEST_SIZE * n))
        Xtr, ytr, mtr = Xtr[: n - n_te], ytr[: n - n_te], mtr[: n - n_te]
    y = np.asarray(ytr, dtype=float).copy()
    if shuffle:
        pos = np.flatnonzero(mtr)
        y[pos] = y[np.random.default_rng(seed).permutation(pos)]
    vt = VarianceThreshold(threshold=0).fit(Xtr)
    sx = MinMaxScaler(feature_range=(-1, 1)).fit(vt.transform(Xtr))
    sy = MinMaxScaler(feature_range=(-1, 1)).fit(y.reshape(-1, 1))
    w = np.where(mtr, SW_MULT, 1.0).astype(np.float32)
    m = XGBRegressor(**ENGINE_PARAMS, seed=seed)
    m.fit(sx.transform(vt.transform(Xtr)), sy.transform(y.reshape(-1, 1)).ravel(), sample_weight=w)

    def _pred(Z: np.ndarray) -> np.ndarray:
        return sy.inverse_transform(m.predict(sx.transform(vt.transform(Z))).reshape(-1, 1)).ravel()

    return _pred(Xte), (_pred(Xin) if Xin is not None and len(Xin) else None)


def windows(oos_end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Окна движка: (начало обучения, T, конец прогноза) с шагом 30 дн от 2023-07-01 до конца 2026 янв–сен."""
    out, t = [], ANCHOR
    while t < oos_end:
        out.append((t - pd.Timedelta(days=TRAIN_DAYS), t, min(t + pd.Timedelta(days=RETRAIN_DAYS), oos_end)))
        t += pd.Timedelta(days=RETRAIN_DAYS)
    return out


def wf_engine(P: dict, yv: np.ndarray, Xv: np.ndarray, n_shuffle: int) -> tuple[pd.Series, dict[int, pd.Series], int]:
    """Walk-forward движка → прогноз seed 42 на крестах окон прогноза и прогнозы на перемешанной метке (сиды стенда)."""
    idx = P["X"].index
    ok = P["Xok"] & np.isfinite(yv)
    cross = P["cross"]
    seeds = st.SHUFFLE_SEEDS[:n_shuffle]
    preds, evs, sh = [], [], {s: [] for s in seeds}
    nwin = 0
    for lo, t, hi in windows(P["oos_end"]):
        tr = np.asarray((idx >= lo) & (idx < t)) & ok
        te = np.asarray((idx >= t) & (idx < hi)) & cross & P["Xok"]
        if tr.sum() < 500 or te.sum() == 0:
            print(f"    окно {t.date()}: пропуск (train {int(tr.sum())}, кресты {int(te.sum())})", flush=True)
            continue
        nwin += 1
        p, _ = fit_engine(Xv[tr], yv[tr], cross[tr], Xv[te], seed=42)
        preds.append(p)
        evs.append(idx[te])
        for s in seeds:
            sh[s].append(fit_engine(Xv[tr], yv[tr], cross[tr], Xv[te], seed=s, shuffle=True)[0])
    ev = evs[0].append(evs[1:])
    return (pd.Series(np.concatenate(preds), index=ev),
            {s: pd.Series(np.concatenate(v), index=ev) for s, v in sh.items()}, nwin)


def _rho(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[m], b[m]).correlation) if m.sum() > 8 else float("nan")


def score_wf(P: dict, label: str, pred: pd.Series, sh: dict[int, pd.Series]) -> dict:
    """IC по годам против пола, ρ(прогноз, R сделки базы), ρ(прогноз, NATR); IS = 2023 (июль–дек) – 2025."""
    y = P["labels"][label][0].reindex(pred.index).to_numpy(float)
    p = pred.to_numpy(float)
    natr = P["natr"].reindex(pred.index).to_numpy(float)
    tr = P["trades"]
    out: dict = {"by_year": {}}
    groups = [(str(yr), np.asarray(pred.index.year == yr)) for yr in YEARS]
    groups.append(("IS", np.asarray(pred.index < pd.Timestamp("2026-01-01", tz="UTC"))))
    for key, sel in groups:
        sel = sel & np.isfinite(y)
        if sel.sum() < 10:
            continue
        ic = float(spearmanr(p[sel], y[sel]).correlation)
        fl = float(np.percentile([abs(float(spearmanr(v.to_numpy(float)[sel], y[sel]).correlation)) for v in sh.values()], 95)) \
            if sh else float("nan")
        g = tr[tr["year"].isin(IS_YEARS)] if key == "IS" else tr[tr["year"] == int(key)]
        pr = pred.reindex(pd.DatetimeIndex(g["t"])).to_numpy(float)
        out["by_year"][key] = {"n": int(sel.sum()), "IC": round(ic, 4), "floor": round(fl, 4),
                               "above": bool(ic > fl) if np.isfinite(fl) else None,
                               "n_trades": int(np.isfinite(pr).sum()), "rho_pred_R": round(_rho(pr, g["R"].to_numpy(float)), 3),
                               "rho_pred_natr": round(_rho(p[sel], natr[sel]), 3)}
    out["years_IC_above_floor"] = [k for k in ("2023", "2024", "2025", "2026") if out["by_year"].get(k, {}).get("above")]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# R0 — контроль выравнивания с движком
# ─────────────────────────────────────────────────────────────────────────────
def engine_predictions(models_dir: str, engine_id: str, head: str) -> pd.DataFrame:
    """Склейка `backtesting_predictions/*_prediction.feather` движка (дубли по date — последнее окно)."""
    fs = sorted(glob.glob(f"{models_dir}/{engine_id}/backtesting_predictions/*_prediction.feather"))
    if not fs:
        raise SystemExit(f"нет прогнозов движка {engine_id}")
    d = pd.concat([pd.read_feather(x)[["date", head, "do_predict"]] for x in fs])
    d["date"] = pd.to_datetime(d["date"], utc=True)
    return d.drop_duplicates("date", keep="last").set_index("date").sort_index()


def mode_r0(P: dict, cfg: dict, out: Path) -> None:
    rc = cfg["r0"]
    res: dict = {}
    df, d = P["df"], P["d"]
    for h in rc["heads"]:
        spec = h["label"]
        y, _, H = l0.build_label(spec, df, d, float(cfg["frame"]["sl_mult"]))
        if spec.get("negate"):
            y = -y
        yv = y.to_numpy(float)
        ecfg = json.loads(Path(f"{rc['engine_cfg_dir']}/{h['engine_id']}.json").read_text())
        cols = [c[2:] if c.startswith("%-") else c for c in ecfg["freqai"]["macross_head_cols"][h["head"]]]
        miss = [c for c in cols if c not in P["X"].columns]
        if miss:
            raise SystemExit(f"{h['engine_id']}: нет признаков в пуле {miss}")
        fl_name = cfg.get("label_fl_set", {}).get(spec["name"], f"t4_op_{spec['name']}")
        fl_set = f.selected_sets({**cfg, "fl_sets": [fl_name]}).get(fl_name, [])
        t0 = datetime.now(timezone.utc)
        ps, _, nwin = wf_engine(P, yv, P["X"][cols].to_numpy(float), 0)
        eng = engine_predictions(rc["models_dir"], h["engine_id"], h["head"])
        e = eng.reindex(ps.index)
        ok = (e[h["head"]].notna() & (e["do_predict"] == 1)).to_numpy()
        # контраст: стенд events V2 (как v3 `pr` / F3) на тех же признаках головы
        P["labels"][spec["name"]] = (y.astype(float), H)
        pv2 = _wf_events(P, cfg, spec["name"], cols)
        rec: dict = {"engine_id": h["engine_id"], "n_feat": len(cols), "cols_eq_lab_set": cols == fl_set,
                     "windows": nwin, "n_cross": int(len(ps)), "n_common": int(ok.sum()), "by_year": {}}
        for yr in YEARS:
            sel = ok & np.asarray(ps.index.year == yr)
            if sel.sum() < 10:
                continue
            a, b = ps.to_numpy(float)[sel], e[h["head"]].to_numpy(float)[sel]
            yy = y.reindex(ps.index[sel]).to_numpy(float)
            v2 = pv2.reindex(ps.index[sel]).to_numpy(float)
            rec["by_year"][str(yr)] = {
                "n": int(sel.sum()), "rho_stand_engine": round(_rho(a, b), 4),
                "pearson_stand_engine": round(float(np.corrcoef(a, b)[0, 1]), 4),
                "max_abs_diff": round(float(np.max(np.abs(a - b))), 5),
                "IC_stand": round(_rho(a, yy), 4), "IC_engine": round(_rho(b, yy), 4),
                "rho_eventsV2_engine": round(_rho(v2, b), 4), "IC_eventsV2": round(_rho(v2, yy), 4)}
        rec["pass_2024"] = bool(rec["by_year"].get("2024", {}).get("rho_stand_engine", 0) >= 0.9)
        res[h["engine_id"]] = rec
        print(f"R0 {h['engine_id']}: признаков {len(cols)} (= набор лаборатории: {rec['cols_eq_lab_set']}), окон {nwin}, "
              f"крестов {len(ps)}, общих {int(ok.sum())}; " + "; ".join(
                  f"{k}: ρ стенд↔движок {v['rho_stand_engine']:+.3f} (Пирсон {v['pearson_stand_engine']:+.3f}, max|Δ| {v['max_abs_diff']}) "
                  f"IC стенд {v['IC_stand']:+.3f} / движок {v['IC_engine']:+.3f}; events V2 ↔ движок {v['rho_eventsV2_engine']:+.3f}"
                  for k, v in rec["by_year"].items()) + f" — {(datetime.now(timezone.utc) - t0).total_seconds():.0f} с", flush=True)
        pd.DataFrame({"stand": ps, "engine": e[h["head"]], "do_predict": e["do_predict"], "eventsV2": pv2.reindex(ps.index),
                      "label": y.reindex(ps.index)}).to_csv(out / f"r0_{h['engine_id']}.csv")
    (out / "r0.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


def _wf_events(P: dict, cfg: dict, label: str, cols: list[str]) -> pd.Series:
    """Прогноз стенда events V2 (фолды L0 365 → 182 дн, только кресты, без весов), seed 42 — без сидов пола."""
    X, idx = P["X"][cols], P["X"].index
    y, H = P["labels"][label]
    yv = y.to_numpy(float)
    Xv = X.to_numpy(np.float32)
    folds = st._folds(idx, H, True, pd.Timestamp(cfg["is_start"], tz="UTC"))
    preds, evs = [], []
    for tr_lo, tr_hi, te_lo, te_hi in folds:
        if te_lo >= P["oos_end"]:
            break
        tr = np.asarray((idx >= tr_lo) & (idx <= tr_hi)) & P["cross"] & P["Xok"] & np.isfinite(yv)
        te = np.asarray((idx >= te_lo) & (idx < te_hi) & (idx < P["oos_end"])) & P["cross"] & P["Xok"]
        if tr.sum() < 40 or te.sum() < 5:
            continue
        preds.append(st._fit_predict(Xv[tr], yv[tr], None, Xv[te], seed=42))
        evs.append(idx[te])
    return pd.Series(np.concatenate(preds), index=evs[0].append(evs[1:]))


# ─────────────────────────────────────────────────────────────────────────────
# F3′ — год X → год Y в режиме движка
# ─────────────────────────────────────────────────────────────────────────────
def fit_eval_engine(P: dict, label: str, Xv: np.ndarray, train_years: tuple[int, ...], test_year: int) -> dict:
    """Обучение на ВСЕХ барах лет train_years (purge H + 6 баров у границ теста), вес ×30 на крестах → тест на крестах test_year."""
    idx = P["X"].index
    y, H = P["labels"][label]
    yv = y.to_numpy(float)
    cross = P["cross"]
    te = f.year_sel(P, test_year, label)
    tr = np.isin(np.asarray(idx.year), train_years) & P["Xok"] & np.isfinite(yv)
    te_pos = np.flatnonzero(np.asarray(idx.year == test_year))
    lo, hi = te_pos.min(), te_pos.max()
    pos = np.arange(len(idx))
    purge = H + st.EMBARGO_BARS
    tr &= ~((pos >= lo - purge) & (pos <= hi + purge))
    trc = tr & cross
    p, p_in = fit_engine(Xv[tr], yv[tr], cross[tr], Xv[te], seed=42, split=False, Xin=Xv[trc])
    a = yv[te]
    ic = float(spearmanr(p, a).correlation)
    sh = [abs(float(spearmanr(fit_engine(Xv[tr], yv[tr], cross[tr], Xv[te], seed=s, shuffle=True, split=False)[0], a).correlation))
          for s in st.SHUFFLE_SEEDS]
    floor = float(np.percentile(sh, 95))
    ps = pd.Series(p, index=idx[te])
    tr_ = P["trades"][P["trades"]["year"] == test_year]
    pr = ps.reindex(pd.DatetimeIndex(tr_["t"])).to_numpy(float)
    return {"train": "+".join(map(str, train_years)), "test": test_year, "n_train_rows": int(tr.sum()), "n_train_cross": int(trc.sum()),
            "n_test": int(te.sum()), "IC": round(ic, 3), "floor": round(floor, 3), "ratio": round(ic / floor, 2) if floor else None,
            "n_trades": int(np.isfinite(pr).sum()), "rho_pred_R": round(_rho(pr, tr_["R"].to_numpy(float)), 3),
            "rho_pred_natr": round(_rho(p, P["natr"].to_numpy(float)[te]), 3),
            "IC_train_fit": round(_rho(p_in, yv[trc]), 3)}


def variants(P: dict, cfg: dict, label: str) -> dict[str, list[str]]:
    """Признаки F3′ / wfe: пул движка (129 + метка креста) и набор лаборатории своей метки (порядок yaml)."""
    out = {"pool": list(P["Xpool"].columns)}
    fl = cfg["label_fl_set"].get(label)
    sets = f.selected_sets(cfg)
    if fl in sets:
        out[f"fl:{fl}"] = [c for c in sets[fl] if c in P["X"].columns]
    # v3.2: набор головы из конфига движка (`macross_head_cols`, порядок конфига) — сверка с набором лаборатории
    eng = (cfg.get("label_engine_cols") or {}).get(label)
    if eng:
        ecfg = json.loads(Path(f"{cfg['r0']['engine_cfg_dir']}/{eng['engine_id']}.json").read_text())
        cols = [c[2:] if c.startswith("%-") else c for c in ecfg["freqai"]["macross_head_cols"][eng["head"]]]
        if out.get(f"fl:{fl}") != cols:
            raise SystemExit(f"{label}: набор головы {eng['engine_id']} ≠ набор лаборатории {fl}")
    return out


def mode_f3e(P: dict, cfg: dict, out: Path, labels: list[str]) -> None:
    for label in labels:
        res = []
        for vname, cols in variants(P, cfg, label).items():
            Xv = P["Xpool"][cols].to_numpy(float)
            for trn, tst in f.F3_SPLITS:
                r = fit_eval_engine(P, label, Xv, trn, tst)
                r.update({"label": label, "features": vname, "n_feat": len(cols)})
                res.append(r)
                print(f"F3′ {label:6s} {vname:16s} {r['train']:>14s} → {tst}: IC {r['IC']:+.3f} (пол {r['floor']:.3f}) "
                      f"ρ(пред,R) {r['rho_pred_R']:+.3f} ρ(пред,NATR) {r['rho_pred_natr']:+.3f} IC_fit {r['IC_train_fit']:+.2f}",
                      flush=True)
        pd.DataFrame(res).to_csv(out / f"f3e_{label}{SUFFIX}.csv", index=False)


# ─────────────────────────────────────────────────────────────────────────────
# wfe — walk-forward движка (пул и набор лаборатории); f4e — стабильные наборы
# ─────────────────────────────────────────────────────────────────────────────
def _wf_block(P: dict, label: str, cols: list[str], out: Path, tag: str) -> dict:
    yv = P["labels"][label][0].to_numpy(float)
    t0 = datetime.now(timezone.utc)
    pred, sh, nwin = wf_engine(P, yv, P["Xpool"][cols].to_numpy(float), len(st.SHUFFLE_SEEDS))
    r = score_wf(P, label, pred, sh)
    r.update({"n_feat": len(cols), "windows": nwin})
    pred.rename("pred").to_frame().to_csv(out / f"wfe_pred_{label}_{tag}{SUFFIX}.csv")
    by = r["by_year"]
    print(f"WF-движок {label:6s} {tag:22s} n={len(cols)} окон {nwin}: " + "; ".join(
        f"{k} IC {v['IC']:+.3f} (пол {v['floor']:.3f}) ρR {v['rho_pred_R']:+.3f} ρNATR {v['rho_pred_natr']:+.3f}" for k, v in by.items())
          + f"; выше пола {r['years_IC_above_floor']} — {(datetime.now(timezone.utc) - t0).total_seconds():.0f} с", flush=True)
    return r


def mode_wfe(P: dict, cfg: dict, out: Path, labels: list[str]) -> None:
    for label in labels:
        res = {vname: _wf_block(P, label, cols, out, vname.replace(":", "_")) for vname, cols in variants(P, cfg, label).items()}
        (out / f"wfe_{label}{SUFFIX}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


def mode_f4e(P: dict, cfg: dict, out: Path, labels: list[str]) -> None:
    v3 = json.loads(Path(cfg["v3_f4_json"]).read_text())
    for label in labels:
        rec: dict = {}
        for vname in ("compact", "all"):
            cols = list(v3[label][vname]["select"]["chosen"].keys())
            # контроль: тот же отбор заново (ρ признак ↔ метка на 2023–2024; от режима модели не зависит)
            top = f.STAB_TOP if vname == "compact" else None
            again, _ = f.stable_set(P, label, (2023, 2024), top)
            r: dict = {"n_feat": len(cols), "same_as_v3_reselect": again == cols}
            if len(cols) >= 2:
                r["wf"] = _wf_block(P, label, cols, out, f"stab_{vname}")
                Xv = P["Xpool"][cols].to_numpy(float)
                r["direct"] = [fit_eval_engine(P, label, Xv, (2023, 2024), 2025), fit_eval_engine(P, label, Xv, (2023, 2024, 2025), 2026)]
                print(f"F4′ {label:6s} {vname:8s} прямое 23-24→25 IC {r['direct'][0]['IC']:+.3f} (пол {r['direct'][0]['floor']:.3f}) "
                      f"ρR {r['direct'][0]['rho_pred_R']:+.3f}; 23-25→26 IC {r['direct'][1]['IC']:+.3f} (пол {r['direct'][1]['floor']:.3f}) "
                      f"ρR {r['direct'][1]['rho_pred_R']:+.3f}; повтор отбора = v3: {r['same_as_v3_reselect']}", flush=True)
            rec[vname] = r
        rec["ft_set_2023_2025"] = v3[label]["ft_set_2023_2025"]["features"]
        (out / f"f4e_{label}{SUFFIX}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=str))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", required=True, help="r0 | f3e | wfe | f4e (цепочка через запятую)")
    ap.add_argument("--labels", default="", help="метки через запятую (по умолчанию все из конфига)")
    ap.add_argument("--node", default="", choices=[""] + list(NODES), help="v3.2: узел XGB блока H (пусто — опора = движок)")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    global ANCHOR, SUFFIX
    if cfg.get("wf_anchor"):
        ANCHOR = pd.Timestamp(cfg["wf_anchor"], tz="UTC")       # v3.2: первое окно движка — из конфига пары
    if args.node:
        ENGINE_PARAMS.update(NODES[args.node])
        SUFFIX = f"_{args.node}"
    print(f"профиль модели: {ENGINE_PARAMS}; первое окно {ANCHOR.date()}; суффикс файлов '{SUFFIX}'", flush=True)
    P = prepare(cfg)
    labels = [s for s in args.labels.split(",") if s] or [s["name"] for s in cfg["labels"]]
    for m in args.mode.split(","):
        t0 = datetime.now(timezone.utc)
        if m == "r0":
            mode_r0(P, cfg, out)
        elif m == "f3e":
            mode_f3e(P, cfg, out, labels)
        elif m == "wfe":
            mode_wfe(P, cfg, out, labels)
        elif m == "f4e":
            mode_f4e(P, cfg, out, labels)
        else:
            raise SystemExit(f"неизвестный режим {m}")
        print(f"== {m} {','.join(labels)} готово за {(datetime.now(timezone.utc) - t0).total_seconds():.0f} с", flush=True)


if __name__ == "__main__":
    main()
