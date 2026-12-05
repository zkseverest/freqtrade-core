"""
Скрин L0 меток-кандидатов OP 2h на барах креста каркаса EMA 10/40 (бриф MACross2h Tier4 v2 §11.3, блок L).

Обёртка над событийным стендом `target_lab._macross_eventlab` (журнал MACross 4h ETH §3.1, §3.9): та же схема
walk-forward (train 365 д скользящее → тест 182 д, purge = H + 6 баров), shuffle-пол (10 сидов, p95),
тавтология-батарея (reference модуля + past_ret_H, vol_percentile_200, atr_pct, dist_atr), модель — профиль V2.
Стенд и модули меток НЕ меняются — функции импортируются как есть.

Отличия обёртки от стенда:
  • метки по направлению креста d (+1 вверх / −1 вниз) для модулей без стороны креста:
      dir: signed    (price_trajectory, trend_scanning) → d × метка (и d × reference модуля);
      dir: dir_param (time_to_tp, excursion_atr)       → метка `direction=long` на кресте вверх, `short` — вниз;
      dir: none      (future_chop)                     → метка без стороны;
      dir: native    (ma_cross_*)                      → модуль уже считает по кресту;
    вне креста метка = 0.0 (запрет #24), хвост без окна → NaN;
  • дополнительный якорь `dir_past_ret_H` = d × past_ret_H (прошлый ход по направлению креста);
  • пул и вердикт — только по IS 2023–2025; 2026 (январь–сентябрь) — справочная строка по годам;
  • пофичевый скан по годам (без модели): число признаков с |ρ| ≥ 0.10 и одним знаком во всех трёх IS-годах
    против того же числа на перемешанной внутри года метке (20 перестановок);
  • связь с деньгами: ρ Спирмена (метка, R сделки) и (предсказание, R) по сделкам каркаса без ML
    (zip `t4v2r_op_base_<год>`), R = profit_ratio / (sl_mult · ATR14[t] / open_rate), t = бар креста
    (open_date − 1 бар); «оракул q25» — Σ R сделок с 25 % худших значений истинной метки (что срезал бы
    идеальный гейт `pred_quantile` 0.25), «модель q25» — то же по предсказанию (без эффекта слота).

Запуск (VPS-2, docker, env MA_CROSS_PRIMARY=10/40/ema, cwd = analytics):
  python -m target_lab._t4v2_op_l0_screen --config target_lab/configs/t4v2_op_l0_screen.yaml --regime events
  python -m target_lab._t4v2_op_l0_screen --config target_lab/configs/t4v2_op_l0_screen.yaml --summary
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import sys
import zipfile
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/home/dev/trade")

import target_lab._macross_eventlab as st  # noqa: E402
from feature_lab.core.pipeline import build_all_groups  # noqa: E402
from analytics.signals._ma_cross_core import atr as ma_atr, cross_dir, primary_params  # noqa: E402

IS_YEARS = (2023, 2024, 2025)
FEAT_RHO_MIN = 0.10
N_PERM = 20


# ─────────────────────────────────────────────────────────────────────────────
# Метки
# ─────────────────────────────────────────────────────────────────────────────
def _call(fn: Callable[..., pd.Series], df: pd.DataFrame, params: dict) -> pd.Series:
    """Вызов compute / reference_feature модуля только с параметрами из его сигнатуры."""
    sig = inspect.signature(fn).parameters
    if any(p.kind == p.VAR_KEYWORD for p in sig.values()):
        kw = dict(params)
    else:
        kw = {k: v for k, v in params.items() if k in sig}
    return fn(df, **kw)


def build_label(spec: dict, df: pd.DataFrame, d: pd.Series, sl_mult: float
                ) -> tuple[pd.Series, pd.Series, int]:
    """Возвращает (метка по направлению креста, reference-фича, горизонт для purge)."""
    mod = importlib.import_module(f"target_lab.targets.{spec['module']}")
    p = dict(spec.get("params", {}))
    how = spec.get("dir", "native")
    H = int(p.get("horizon", p.get("max_bars", 24)))
    on = d != 0

    if how == "dir_param":
        yl = _call(mod.compute, df, {**p, "direction": "long"}).astype(float)
        ys = _call(mod.compute, df, {**p, "direction": "short"}).astype(float)
        y = yl.where(d > 0, ys.where(d < 0, 0.0))
    else:
        raw = _call(mod.compute, df, p).astype(float)
        if how == "signed":
            y = (raw * d).where(on, 0.0)
        elif how == "none":
            y = raw.where(on, 0.0)
        else:  # native — модуль уже по кресту, вне креста 0.0
            y = raw
    if spec.get("post") == "pct":
        # outcome_pct движка: R × sl_mult × ATR[t] / open[t+1] × 100 (MACrossFreqAI_2h._build_label)
        nxt = df["open"].shift(-1)
        y = (y * sl_mult * ma_atr(df) / nxt * 100.0).where(on, 0.0)
    y = y.copy()
    y.iloc[-(H + 1):] = np.nan

    if hasattr(mod, "reference_feature"):
        ref = _call(mod.reference_feature, df, p).astype(float)
        if how == "signed":
            ref = ref * d
    else:
        # модуль без собственного якоря (future_chop) — универсальный past-only, как в стенде
        ref = ((df["close"] - df["close"].shift(24)) / ma_atr(df)).clip(-10, 10)
    return y.rename(spec["name"]), ref, H


# ─────────────────────────────────────────────────────────────────────────────
# Сделки каркаса без ML
# ─────────────────────────────────────────────────────────────────────────────
def load_trades(cfg: dict, df: pd.DataFrame, d: pd.Series) -> pd.DataFrame:
    """Сделки базы по годам → бар креста t, R, год. Сверка стороны сделки со знаком креста."""
    a = ma_atr(df)
    tf = pd.Timedelta(minutes=int(cfg["frame"].get("timeframe_minutes", 120)))
    sl = float(cfg["frame"]["sl_mult"])
    rows = []
    for yr in cfg["trade_years"]:
        path = cfg["trades_glob"].format(year=yr)
        if not os.path.exists(path):
            print(f"  нет zip сделок: {path}")
            continue
        with zipfile.ZipFile(path) as z:
            name = [n for n in z.namelist() if n.endswith(".json") and not n.endswith("_config.json")][0]
            data = json.loads(z.read(name))
        strat = next(iter(data["strategy"].values()))
        for tr in strat["trades"]:
            od = pd.Timestamp(tr["open_date"])
            od = od.tz_localize("UTC") if od.tzinfo is None else od.tz_convert("UTC")
            if od.year != yr:
                continue
            t = od - tf
            side = -1.0 if tr.get("is_short") else 1.0
            ok = t in d.index and float(d.get(t, 0.0)) == side
            at = float(a.get(t, np.nan)) if t in a.index else np.nan
            r = (float(tr["profit_ratio"]) / (sl * at / float(tr["open_rate"]))
                 if ok and np.isfinite(at) and at > 0 else np.nan)
            rows.append({"year": yr, "t": t, "matched": ok, "R": r,
                         "profit_abs": float(tr["profit_abs"]), "exit": tr.get("exit_reason", "")})
    out = pd.DataFrame(rows)
    if len(out):
        for yr, g in out.groupby("year"):
            print(f"  сделки {yr}: {len(g)}, сопоставлено с крестом {int(g['matched'].sum())}, "
                  f"Σ USDT {g['profit_abs'].sum():+.1f}")
    return out


def money_block(trades: pd.DataFrame, y: pd.Series, pred: pd.Series | None, better: str) -> dict:
    """ρ(метка, R), ρ(предсказание, R) и Σ R 25 % «худших» по году (оракул / модель)."""
    if trades is None or not len(trades):
        return {}
    tm = trades[trades["matched"] & trades["R"].notna()].copy()
    tm["y"] = y.reindex(tm["t"]).to_numpy()
    tm["p"] = pred.reindex(tm["t"]).to_numpy() if pred is not None else np.nan
    sgn = 1.0 if better == "high" else -1.0
    res: dict[str, dict] = {}
    for key, g in list(tm.groupby("year")) + [("IS", tm[tm["year"].isin(IS_YEARS)])]:
        g = g[g["y"].notna()]
        if len(g) < 8:
            continue
        rec = {"n": int(len(g)), "sumR": round(float(g["R"].sum()), 2)}
        rec["rho_y_R"] = round(float(spearmanr(g["y"], g["R"]).correlation), 3)
        k = max(1, int(round(0.25 * len(g))))
        worst = g.assign(s=sgn * g["y"]).nsmallest(k, "s")
        rec["oracle_q25_cutR"] = round(float(worst["R"].sum()), 2)
        gp = g[g["p"].notna()]
        if len(gp) >= 8:
            rec["n_pred"] = int(len(gp))
            rec["rho_p_R"] = round(float(spearmanr(gp["p"], gp["R"]).correlation), 3)
            kp = max(1, int(round(0.25 * len(gp))))
            wp = gp.assign(s=sgn * gp["p"]).nsmallest(kp, "s")
            rec["model_q25_cutR"] = round(float(wp["R"].sum()), 2)
        res[str(key)] = rec
    return res


# ─────────────────────────────────────────────────────────────────────────────
# Пофичевый скан (без модели)
# ─────────────────────────────────────────────────────────────────────────────
def _rank_corr_matrix(Xr: np.ndarray, yr: np.ndarray) -> np.ndarray:
    """Spearman каждого столбца рангов Xr с рангами yr (векторно)."""
    xs = Xr - Xr.mean(axis=0)
    ys = yr - yr.mean()
    den = np.sqrt((xs ** 2).sum(axis=0) * (ys ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return (xs * ys[:, None]).sum(axis=0) / den


def feature_scan(X: pd.DataFrame, y: pd.Series, ev: np.ndarray) -> dict:
    """По годам: max |ρ| признака с меткой на крестах; число признаков, устойчивых по знаку 3/3 IS-года."""
    idx = X.index
    out: dict = {"by_year": {}}
    rho_y: dict[int, np.ndarray] = {}
    ranks: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for yr in IS_YEARS + (2026,):
        sel = ev & (idx.year == yr)
        if sel.sum() < 20:
            continue
        Xr = X[sel].rank().to_numpy(float)
        yv = y[sel].rank().to_numpy(float)
        r = _rank_corr_matrix(Xr, yv)
        j = int(np.nanargmax(np.abs(r)))
        out["by_year"][str(yr)] = {"n": int(sel.sum()), "max_abs_rho": round(float(np.nanmax(np.abs(r))), 3),
                                   "top": X.columns[j], "top_rho": round(float(r[j]), 3)}
        rho_y[yr] = r
        ranks[yr] = (Xr, yv)
    if all(yr in rho_y for yr in IS_YEARS):
        R = np.vstack([rho_y[yr] for yr in IS_YEARS])
        stable = (np.abs(R) >= FEAT_RHO_MIN).all(axis=0) & (np.abs(np.sign(R).sum(axis=0)) == 3)
        out["stable_n"] = int(stable.sum())
        out["stable_top"] = [f"{X.columns[j]}({R[:, j].mean():+.2f})"
                             for j in np.argsort(-np.abs(R.mean(axis=0)) * stable)[:3] if stable[j]]
        rng = np.random.default_rng(7)
        null = []
        for _ in range(N_PERM):
            Rn = np.vstack([_rank_corr_matrix(ranks[yr][0], rng.permutation(ranks[yr][1])) for yr in IS_YEARS])
            null.append(int(((np.abs(Rn) >= FEAT_RHO_MIN).all(axis=0)
                             & (np.abs(np.sign(Rn).sum(axis=0)) == 3)).sum()))
        out["stable_null_mean"] = round(float(np.mean(null)), 2)
        out["stable_null_p95"] = float(np.percentile(null, 95))
        if 2026 in rho_y:
            # тот же знак в 2026 у устойчивых признаков (справочно)
            same = np.sign(rho_y[2026][stable]) == np.sign(R[:, stable].mean(axis=0))
            out["stable_same_sign_2026"] = f"{int(same.sum())}/{int(stable.sum())}"
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Модель: walk-forward по схеме стенда
# ─────────────────────────────────────────────────────────────────────────────
def model_screen(y: pd.Series, ref: pd.Series, H: int, X: pd.DataFrame, Xv: np.ndarray, Xok: np.ndarray,
                 df: pd.DataFrame, mask: np.ndarray, d: pd.Series, regime: str, cfg: dict
                 ) -> tuple[dict, pd.Series | None]:
    idx = df.index
    is_start = pd.Timestamp(cfg["is_start"], tz="UTC")
    is_end = pd.Timestamp(cfg["is_end"], tz="UTC")
    oos_end = pd.Timestamp(cfg["oos_ref_end"], tz="UTC")
    folds = st._folds(idx, H, True, is_start)     # фолды 2023–2025 совпадают с IS-режимом стенда
    yv = y.to_numpy(float)
    yok = np.isfinite(yv)
    preds, act, evs = [], [], []
    sh = {s: [] for s in st.SHUFFLE_SEEDS}
    ntr = []
    for tr_lo, tr_hi, te_lo, te_hi in folds:
        if te_lo >= oos_end:
            break
        tr = (idx >= tr_lo) & (idx <= tr_hi)
        te = (idx >= te_lo) & (idx < te_hi) & (idx < oos_end)
        if regime == "events":
            tr = tr & mask
        ok_tr = tr & Xok & yok
        ok_te = te & mask & Xok & yok
        if ok_tr.sum() < 40 or ok_te.sum() < 5:
            print(f"    фолд {te_lo.date()}: пропуск (train {int(ok_tr.sum())}, test {int(ok_te.sum())})")
            continue
        w = np.where(mask[ok_tr], st.SW_MULT, 1.0) if regime == "allbars" else None
        Xtr, ytr, Xte = Xv[ok_tr], yv[ok_tr], Xv[ok_te]
        ntr.append(int(ok_tr.sum()))
        preds.append(st._fit_predict(Xtr, ytr, w, Xte, seed=42))
        act.append(yv[ok_te])
        evs.append(idx[ok_te])
        for s in st.SHUFFLE_SEEDS:
            sh[s].append(st._fit_predict(Xtr, ytr, w, Xte, seed=s, shuffle=True))
    if not preds:
        return {"verdict": "NO-DATA"}, None
    p = np.concatenate(preds)
    a = np.concatenate(act)
    ev = evs[0].append(evs[1:]) if len(evs) > 1 else evs[0]
    shc = {s: np.concatenate(sh[s]) for s in st.SHUFFLE_SEEDS}
    is_m = np.asarray(ev < is_end)

    def _ic(sel: np.ndarray) -> tuple[float, float]:
        ic = float(spearmanr(p[sel], a[sel]).correlation)
        fl = float(np.percentile([abs(spearmanr(shc[s][sel], a[sel]).correlation)
                                  for s in st.SHUFFLE_SEEDS], 95))
        return ic, fl

    anchors = st._anchors(df, H)
    anchors["dir_past_ret_H"] = anchors["past_ret_H"] * d
    battery = {"reference": ref} | anchors
    bat_ev = {nm: s.reindex(ev).to_numpy(float) for nm, s in battery.items()}

    def _triv(sel: np.ndarray) -> dict[str, float]:
        o = {}
        for nm, v in bat_ev.items():
            m2 = sel & np.isfinite(v) & np.isfinite(a)
            o[nm] = abs(float(spearmanr(v[m2], a[m2]).correlation)) if m2.sum() > 20 else np.nan
        return o

    ic, floor = _ic(is_m)
    triv = _triv(is_m)
    trivial = float(np.nanmax(list(triv.values())))
    by_year = {}
    for yr in sorted(set(ev.year)):
        sel = np.asarray(ev.year == yr)
        if sel.sum() < 10:
            continue
        ic_y, fl_y = _ic(sel)
        tv = _triv(sel)
        k = max(tv, key=lambda z: -1 if not np.isfinite(tv[z]) else tv[z])
        by_year[str(yr)] = {"n": int(sel.sum()), "IC": round(ic_y, 4), "floor": round(fl_y, 4),
                            "ratio": round(ic_y / fl_y, 2) if fl_y else None,
                            "anchor_max": round(float(tv[k]), 4), "anchor_name": k}
    volp = anchors["vol_percentile_200"].reindex(ev).to_numpy(float)
    ic_partial = st._partial_spearman(p[is_m], a[is_m], volp[is_m])
    if abs(ic) <= floor + st.FLOOR_MARGIN:
        verdict = "NOISE"
    elif abs(ic) - trivial < st.TRIVIAL_MARGIN:
        verdict = "ANCHOR"
    else:
        verdict = "CANDIDATE"
    yrs_above = sum(1 for yr in IS_YEARS if str(yr) in by_year
                    and (by_year[str(yr)]["ratio"] or 0) > 1.0)
    res = {"regime": regime, "verdict": verdict, "IC": round(ic, 4), "IC_partial_vol": round(ic_partial, 4),
           "floor_p95": round(floor, 4), "trivial_max": round(trivial, 4),
           "trivial_by": {k: (round(v, 4) if np.isfinite(v) else None) for k, v in triv.items()},
           "years_above_floor_IS": yrs_above, "by_year": by_year,
           "n_events_test_IS": int(is_m.sum()), "n_events_2026": int((~is_m).sum()),
           "n_folds": len(preds), "train_rows_median": int(np.median(ntr)) if ntr else 0}
    return res, pd.Series(p, index=ev)


# ─────────────────────────────────────────────────────────────────────────────
def summary(cfg: dict, out_dir: Path) -> None:
    """Сводная markdown-таблица по всем JSON каталога."""
    lines = ["| метка | режим | вердикт IS | IC пул / пол / якорь (имя) | IC по годам 23/24/25 (ratio) · 26 | "
             "лет > пола | стаб. признаков (null) | ρ(метка,R) 23/24/25 · 26 | ρ(пред,R) IS | оракул q25 ΣR IS | модель q25 ΣR IS |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for spec in cfg["labels"]:
        for regime in ("events", "events_F3", "allbars", "allbars_F3"):
            f = out_dir / f"{spec['name']}__{regime}.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            m, fs, mo = r.get("model", {}), r.get("feat", {}), r.get("money", {})
            by = m.get("by_year", {})
            yr_s = " / ".join(f"{by[y]['IC']:+.2f}({by[y]['ratio']})" if y in by else "—"
                              for y in ("2023", "2024", "2025"))
            yr26 = f"{by['2026']['IC']:+.2f}" if "2026" in by else "—"
            tb = m.get("trivial_by", {})
            tname = max(tb, key=lambda z: tb[z] or -1) if tb else "—"
            mr = " / ".join(f"{mo[y]['rho_y_R']:+.2f}" if y in mo else "—" for y in ("2023", "2024", "2025"))
            mr26 = f"{mo['2026']['rho_y_R']:+.2f}" if "2026" in mo else "—"
            isb = mo.get("IS", {})
            lines.append(
                f"| {spec['name']} | {regime} | {m.get('verdict')} | {m.get('IC', float('nan')):+.3f} / "
                f"{m.get('floor_p95', float('nan')):.3f} / {m.get('trivial_max', float('nan')):.3f} ({tname}) | "
                f"{yr_s} · {yr26} | {m.get('years_above_floor_IS')}/3 | "
                f"{fs.get('stable_n', '—')} ({fs.get('stable_null_mean', '—')}) | {mr} · {mr26} | "
                f"{isb.get('rho_p_R', '—')} | {isb.get('oracle_q25_cutR', '—')} из {isb.get('sumR', '—')} | "
                f"{isb.get('model_q25_cutR', '—')} |")
    txt = "\n".join(lines)
    (out_dir / "summary.md").write_text(txt + "\n")
    print(txt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--regime", default="events", choices=["events", "allbars"])
    ap.add_argument("--labels", default="", help="через запятую; пусто = все из конфига")
    ap.add_argument("--ladder", default="", choices=["", "F1", "F2", "F3"],
                    help="ступень лестницы признаков стенда (F3 = 34 признака, журнал ETH 4h §3.6); пусто = все")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.summary:
        summary(cfg, out_dir)
        return

    env = os.environ.get("MA_CROSS_PRIMARY", "")
    if env.strip() != cfg["ma_cross_primary"]:
        raise SystemExit(f"MA_CROSS_PRIMARY={env!r} ≠ конфиг {cfg['ma_cross_primary']!r}")
    df = pd.read_feather(cfg["data"]).set_index("date")
    df = df[~df.index.duplicated(keep="first")].sort_index()
    sp, lp, kd = primary_params()
    d = cross_dir(df, sp, lp, kd).astype(float)
    mask = (d != 0).to_numpy()
    X, _ = build_all_groups(df, cfg["groups"])
    tag = args.regime
    if args.ladder:
        # фиксированная ступень лестницы стенда (не отбор под метку — без заглядывания в окно теста)
        cols = [c for c in st.LADDER[args.ladder] if c in X.columns]
        missing = set(st.LADDER[args.ladder]) - set(cols)
        if missing:
            raise SystemExit(f"нет колонок ступени {args.ladder}: {sorted(missing)}")
        X = X[cols]
        tag = f"{args.regime}_{args.ladder}"
    X = X.astype("float32")
    Xv = X.to_numpy()
    Xok = X.notna().all(axis=1).to_numpy()
    print(f"Данные {df.index.min()} … {df.index.max()} ({len(df)} баров), крест {sp}/{lp}/{kd}: "
          f"{int(mask.sum())} событий; признаков {X.shape[1]}; режим {args.regime}")
    for yr in IS_YEARS + (2026,):
        print(f"  крестов {yr}: {int((mask & (df.index.year == yr)).sum())}, из них с полными признаками "
              f"{int((mask & Xok & (df.index.year == yr)).sum())}")
    trades = load_trades(cfg, df, d)
    want = set(filter(None, args.labels.split(",")))
    for spec in cfg["labels"]:
        if want and spec["name"] not in want:
            continue
        y, ref, H = build_label(spec, df, d, float(cfg["frame"]["sl_mult"]))
        ev_ok = mask & Xok & np.isfinite(y.to_numpy(float))
        yc = y[mask & np.isfinite(y.to_numpy(float))]
        desc = {"n": int(len(yc)), "mean": round(float(yc.mean()), 4), "std": round(float(yc.std()), 4),
                "q25": round(float(yc.quantile(0.25)), 4), "q75": round(float(yc.quantile(0.75)), 4),
                "share_zero": round(float((yc == 0).mean()), 3)}
        fs = feature_scan(X, y, ev_ok)
        m, pred = model_screen(y, ref, H, X, Xv, Xok, df, mask, d, args.regime, cfg)
        mo = money_block(trades, y, pred, spec.get("better", "high"))
        rec = {"label": spec, "H_purge": H, "desc_on_cross": desc, "feat": fs, "model": m, "money": mo}
        (out_dir / f"{spec['name']}__{tag}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=1, default=str))
        by = m.get("by_year", {})
        print(f"{spec['name']:12s} {tag:10s} {m.get('verdict'):9s} IC={m.get('IC')} пол={m.get('floor_p95')} "
              f"якорь={m.get('trivial_max')} годы={[(k, v['IC'], v['ratio']) for k, v in by.items()]} "
              f"стаб={fs.get('stable_n')}({fs.get('stable_null_mean')}) "
              f"ρR={[(k, v.get('rho_y_R')) for k, v in mo.items()]}", flush=True)


if __name__ == "__main__":
    main()
