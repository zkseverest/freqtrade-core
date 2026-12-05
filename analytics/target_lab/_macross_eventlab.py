"""
Событийный стенд линии MACross — условный скрин таргетов на барах пересечения.

ЗАЧЕМ ОТДЕЛЬНЫЙ СТЕНД. Штатный `target_lab.screen_v2` считает метрики на ВСЕХ барах, а метки
этой линии вне креста равны 0.0 (запрет #24 — NaN-маска разваливает обучение FreqAI). Прямое
применение screen_v2 усреднило бы сигнал по 97% баров, где события нет, и дало бы неверный
вердикт. Здесь та же дисциплина, но условно на барах маски `ma_cross_any`.

ЧТО СЧИТАЕТ ЗА ОДИН ПРОГОН НА ТАРГЕТ:
  1. MODEL-IC честный forward: скользящее окно train 365 дней → тест на следующем отрезке,
     покрытие всей IS-оценки; предсказания склеиваются в СПЛОШНУЮ out-of-sample серию,
     Spearman считается по ней (а не медианой по фолдам — медиана завышает).
  2. Purge = горизонт метки, embargo = 6 баров: из хвоста train убираются наблюдения,
     чьё окно будущего заходит в тест.
  3. Shuffle-пол: та же схема с перемешанным y_train, сиды 11/22/33 → p95.
  4. Тавтология-батарея: |IC| reference-фичи модуля + универсальные якоря
     (past_ret_H, vol_percentile_200, atr_pct, dist_atr — геометрия самого паттерна).
  5. Два режима обучения:
       events  — только бары креста (~61 событие в окне) — диагностический;
       allbars — все бары + sample_weight × N на крестах (2190 строк) — основной,
                 совпадает с тем, как реально учится FreqAI.
  6. ВЕРДИКТ:
       NOISE      — IC ≤ пола
       ANCHOR     — IC > пола, но model − trivial < 0.05 (метка сводится к якорю)
       CANDIDATE  — IC > пола И model > trivial + 0.05

Запуск:
  cd /home/dev/trade/analytics
  python3 -m target_lab._macross_eventlab --targets ma_cross_outcome,ma_cross_stop_survival
  python3 -m target_lab._macross_eventlab --targets ma_cross_outcome --regime events
  python3 -m target_lab._macross_eventlab --targets ma_cross_outcome --oos   # ⚠️ только в финале

⚠️ OOS (2026-01+) по умолчанию НЕ трогается. Флаг `--oos` открывает его — использовать один раз.
"""
from __future__ import annotations

import argparse
import os
import importlib
import inspect
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/home/dev/trade")

from feature_lab.core.pipeline import build_all_groups  # noqa: E402
from analytics.signals._ma_cross_core import atr as ma_atr, primary_params, spread  # noqa: E402
from analytics.signals.ma_cross_any import compute as cross_mask  # noqa: E402

DATA = os.environ.get(
    "MACROSS_DATA",
    "/home/dev/trade/user-data-ai/data/binance/futures/ETH_USDT_USDT-4h-futures.feather")
GROUPS = ["ma_geometry", "ma_geometry_ext", "ma_cross_context"]

BARS_PER_DAY = 6
TRAIN_DAYS = 365
TEST_DAYS = 182
EMBARGO_BARS = 6
IS_START = pd.Timestamp("2023-01-01", tz="UTC")
IS_END = pd.Timestamp("2026-01-01", tz="UTC")

FLOOR_MARGIN = 0.02
TRIVIAL_MARGIN = 0.05
# 10 сидов вместо 3: при 3 сидах оценка p95 сама была случайной величиной — при одинаковом
# n=58 пол гулял от 0.039 до 0.327 (журнал §3.9 п.7). С 10 сидами оценка пола устойчива.
SHUFFLE_SEEDS = (11, 22, 33, 44, 55, 66, 77, 88, 99, 111)
SW_MULT = 10.0                    # sample_weight × N на барах креста в режиме allbars

# ── Ступени лестницы признаков M3a (журнал §8, часть D) ─────────────────────
LADDER: dict[str, list[str]] = {
    "F1": [  # 8 — ядро креста
        "ma_geometry__dist", "ma_geometry__dist_vel", "ma_geometry__slope_short_5",
        "ma_geometry__slope_long_10", "ma_geometry__slope_diff_5",
        "ma_geometry__bars_since_cross", "ma_geometry__n_cross_50", "ma_geometry__signal_dir",
    ],
    "F2": [  # 18 — геометрия креста целиком, компактно
        "ma_geometry__dist", "ma_geometry__dist_vel", "ma_geometry__dist_acc",
        "ma_geometry__dist_lag1", "ma_geometry__dist_lag3", "ma_geometry__dist_z_50",
        "ma_geometry__slope_short_5", "ma_geometry__slope_short_10",
        "ma_geometry__slope_long_10", "ma_geometry__slope_long_20",
        "ma_geometry__slope_diff_5", "ma_geometry__slope_short_r2_10",
        "ma_geometry__approach_gap", "ma_geometry__cross_strength",
        "ma_geometry__bars_since_cross", "ma_geometry__prev_state_len",
        "ma_geometry__n_cross_50", "ma_geometry__signal_dir",
    ],
}
LADDER["F3"] = LADDER["F2"] + [   # 34 — F2 + контекст-ядро 16
    "ma_cross_context__adx_14", "ma_cross_context__adx_slope_5",
    "ma_cross_context__di_diff", "ma_cross_context__adx_x_dir",
    "ma_cross_context__natr_14", "ma_cross_context__atr_ratio_7_28",
    "ma_cross_context__bb_width_rank_200", "ma_cross_context__squeeze_age",
    "ma_cross_context__cusum_net_f", "ma_cross_context__cusum_fill_pos_f",
    "ma_cross_context__cusum_bars_since_f", "ma_cross_context__cusum_dir_agree",
    "ma_cross_context__dist_high_w1", "ma_cross_context__dist_low_w1",
    "ma_cross_context__pos_in_w1", "ma_cross_context__range_w1",
]

# ── Блоки признаков для ablation, матрица M3c (журнал §8, часть D) ──────────
# Блок = смысловая группа. Ablation убирает ОДИН блок из полного набора и меряет потерю.
def _block_of(col: str) -> str:
    grp, _, nm = col.partition("__")
    if grp == "ma_geometry_ext":
        return "ribbon"                       # лента средних, кривизна, регрессия расстояния
    if grp == "ma_geometry":
        if nm.startswith(("px_vs", "bar_above")):
            return "px"                       # положение цены относительно средних
        if nm.startswith("dist"):
            return "dist"                     # расстояние средних и его динамика
        if nm.startswith("slope"):
            return "slope"                    # наклоны средних
        if nm in ("signal_dir", "state_sign", "cross_strength", "approach_gap", "body",
                  "bar_range", "body_to_range", "close_pos_in_bar", "upper_wick", "lower_wick"):
            return "event"                    # геометрия события и свеча сигнала
        return "history"                      # история крестов, пила, efficiency
    if grp == "ma_cross_context":
        if nm.startswith(("adx", "di_")):
            return "adx"                      # сила тренда
        if nm.startswith("cusum"):
            return "cusum"                    # накопление сдвига
        if nm.startswith(("dist_high", "dist_low", "pos_in_", "range_", "gap_",
                          "bars_since_high", "bars_since_low", "break_")):
            return "levels"                   # уровни экстремумов
        return "vol"                          # волатильность
    return "other"


BLOCKS = ["px", "dist", "slope", "event", "history", "ribbon", "adx", "vol", "cusum", "levels"]

# Профиль модели V2 «сбалансированный» (журнал §7, матрица M4)
MODEL_PARAMS = dict(n_estimators=500, learning_rate=0.04, max_depth=5,
                    subsample=0.85, colsample_bytree=0.8, gamma=0.05,
                    reg_alpha=0.03, reg_lambda=2.0, tree_method="hist",
                    n_jobs=4, verbosity=0)


def _load() -> pd.DataFrame:
    df = pd.read_feather(DATA).set_index("date")
    return df[~df.index.duplicated(keep="first")].sort_index()


def _target(name: str, df: pd.DataFrame, params: dict) -> tuple[pd.Series, pd.Series, int]:
    """Возвращает (метка, reference-фича, горизонт в барах)."""
    mod = importlib.import_module(f"target_lab.targets.{name}")
    sig = inspect.signature(mod.compute).parameters
    kw = {k: v for k, v in params.items() if k in sig}
    y = mod.compute(df, **kw)
    if hasattr(mod, "reference_feature"):
        rkw = {k: v for k, v in kw.items()
               if k in inspect.signature(mod.reference_feature).parameters}
        ref = mod.reference_feature(df, **rkw)
    else:
        # модуль без собственного якоря (напр. future_chop) — берём универсальный past-only
        ref = (df["close"] - df["close"].shift(24)) / ma_atr(df)
        ref = ref.clip(-10, 10).rename("ref_generic_past_ret")
    horizon = int(kw.get("horizon", kw.get("max_bars", 24)))
    return y, ref, horizon


def _anchors(df: pd.DataFrame, horizon: int) -> dict[str, pd.Series]:
    """Универсальные past-only якоря тавтология-батареи."""
    c, a = df["close"], ma_atr(df)
    sp, lp, kind = primary_params()
    natr = a / c
    return {
        "past_ret_H": ((c - c.shift(horizon)) / a).clip(-10, 10),
        "vol_percentile_200": natr.rolling(200, min_periods=100).rank(pct=True),
        "atr_pct": natr,
        "dist_atr": (spread(df, sp, lp, kind) / a).clip(-10, 10),
    }


def _folds(index: pd.DatetimeIndex, horizon: int, use_oos: bool,
           is_start: pd.Timestamp = IS_START) -> list[tuple]:
    """Скользящее окно: train фиксированной длины → тест на следующем отрезке."""
    out, purge = [], horizon + EMBARGO_BARS
    end = index.max() if use_oos else IS_END
    t = is_start + pd.Timedelta(days=TRAIN_DAYS)
    while t + pd.Timedelta(days=TEST_DAYS) <= end + pd.Timedelta(days=TEST_DAYS):
        te_hi = min(t + pd.Timedelta(days=TEST_DAYS), end)
        if te_hi <= t:
            break
        tr_lo = t - pd.Timedelta(days=TRAIN_DAYS)
        tr_hi_pos = index.searchsorted(t) - purge
        if tr_hi_pos <= 0:
            break
        out.append((tr_lo, index[tr_hi_pos], t, te_hi))
        t = te_hi
    return out


def _fit_predict(Xtr, ytr, wtr, Xte, seed: int, shuffle: bool = False) -> np.ndarray:
    y = ytr.copy()
    if shuffle:
        y = np.random.default_rng(seed).permutation(y)
    n = max(len(ytr), 1)
    mcw = max(2, int(round(0.007 * n)))       # 0.7% от N — профиль V2 (журнал §7)
    m = XGBRegressor(**MODEL_PARAMS, min_child_weight=mcw, random_state=seed)
    m.fit(Xtr, y, sample_weight=wtr)
    return m.predict(Xte)


def _partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """
    Частная ранговая корреляция x и y при исключённом z.

    Отвечает на вопрос «добавляет ли модель что-то СВЕРХ якоря z». Если обычный IC высок,
    а частный близок к нулю — модель переоткрыла якорь и своего вклада не имеет.
    """
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if ok.sum() < 20:
        return float("nan")
    rxy = spearmanr(x[ok], y[ok]).correlation
    rxz = spearmanr(x[ok], z[ok]).correlation
    ryz = spearmanr(y[ok], z[ok]).correlation
    den = np.sqrt(max(1e-12, (1 - rxz ** 2) * (1 - ryz ** 2)))
    return float((rxy - rxz * ryz) / den)


def screen(target: str, params: dict, X: pd.DataFrame, df: pd.DataFrame,
           mask: pd.Series, regime: str, use_oos: bool, sw_mult: float = SW_MULT,
           is_start: pd.Timestamp = IS_START) -> dict:
    y, ref, horizon = _target(target, df, params)
    anchors = _anchors(df, horizon)
    folds = _folds(df.index, horizon, use_oos, is_start)

    preds, actual, idxs = [], [], []
    sh_preds = {s: [] for s in SHUFFLE_SEEDS}
    n_train_rows: list[int] = []

    for tr_lo, tr_hi, te_lo, te_hi in folds:
        tr = (df.index >= tr_lo) & (df.index <= tr_hi)
        te = (df.index >= te_lo) & (df.index < te_hi)
        if regime == "events":
            tr = tr & mask.to_numpy()
        te_ev = te & mask.to_numpy()             # оценка ВСЕГДА только на барах креста
        ok_tr = tr & X.notna().all(axis=1).to_numpy() & y.notna().to_numpy()
        ok_te = te_ev & X.notna().all(axis=1).to_numpy() & y.notna().to_numpy()
        if ok_tr.sum() < 40 or ok_te.sum() < 5:
            continue
        Xtr, ytr = X[ok_tr].to_numpy(), y[ok_tr].to_numpy()
        Xte = X[ok_te].to_numpy()
        w = np.where(mask.to_numpy()[ok_tr], sw_mult, 1.0) if regime == "allbars" else None
        n_train_rows.append(int(ok_tr.sum()))

        preds.append(_fit_predict(Xtr, ytr, w, Xte, seed=42))
        actual.append(y[ok_te].to_numpy())
        idxs.append(df.index[ok_te])
        for s in SHUFFLE_SEEDS:
            sh_preds[s].append(_fit_predict(Xtr, ytr, w, Xte, seed=s, shuffle=True))

    if not preds:
        return {"target": target, "verdict": "NO-DATA"}

    p = np.concatenate(preds)
    a = np.concatenate(actual)
    ic = float(spearmanr(p, a).correlation)
    floor = float(np.percentile(
        [abs(spearmanr(np.concatenate(sh_preds[s]), a).correlation) for s in SHUFFLE_SEEDS], 95))

    ev_idx = idxs[0].append(idxs[1:]) if len(idxs) > 1 else idxs[0]
    # ⛔ агрегат по всей серии маскирует год, в котором модель ломается (протокол агента 06).
    # IC считаем ОТДЕЛЬНО по каждому календарному году теста + shuffle-пол того же года.
    by_year: dict[str, dict] = {}
    sh_cat = {s: np.concatenate(sh_preds[s]) for s in SHUFFLE_SEEDS}
    for yr in sorted(set(ev_idx.year)):
        sel = (ev_idx.year == yr)
        if sel.sum() < 10:
            continue
        ic_y = float(spearmanr(p[sel], a[sel]).correlation)
        fl_y = float(np.percentile([abs(spearmanr(sh_cat[s][sel], a[sel]).correlation)
                                    for s in SHUFFLE_SEEDS], 95))
        by_year[str(yr)] = {"n": int(sel.sum()), "IC": round(ic_y, 4),
                            "floor": round(fl_y, 4),
                            "ratio": round(ic_y / fl_y, 2) if fl_y else None}
    # частная корреляция модели с меткой при исключённом якоре волатильности
    volp_all = _anchors(df, horizon)["vol_percentile_200"].reindex(ev_idx).to_numpy()
    ic_partial = _partial_spearman(p, a, volp_all)
    triv = {}
    for nm, s in ({"reference": ref} | anchors).items():
        v = s.reindex(ev_idx).to_numpy()
        m2 = np.isfinite(v) & np.isfinite(a)
        triv[nm] = abs(float(spearmanr(v[m2], a[m2]).correlation)) if m2.sum() > 20 else np.nan
    trivial = float(np.nanmax(list(triv.values())))

    if abs(ic) <= floor + FLOOR_MARGIN:
        verdict = "NOISE"
    elif abs(ic) - trivial < TRIVIAL_MARGIN:
        verdict = "ANCHOR"
    else:
        verdict = "CANDIDATE"

    return {"target": target, "params": params, "regime": regime, "sw_mult": sw_mult,
            "verdict": verdict,
            "IC": round(ic, 4), "IC_partial_vol": round(ic_partial, 4),
            "floor_p95": round(floor, 4), "trivial_max": round(trivial, 4),
            "trivial_by": {k: (round(v, 4) if np.isfinite(v) else None) for k, v in triv.items()},
            "by_year": by_year,
            "n_events_test": int(len(a)), "n_folds": len(preds),
            "train_rows_median": int(np.median(n_train_rows)) if n_train_rows else 0,
            "n_features": X.shape[1]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True, help="через запятую, модули target_lab.targets")
    ap.add_argument("--regime", default="allbars", choices=["allbars", "events"])
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--ablate", default="",
                    help="убрать один блок признаков: " + ",".join(BLOCKS))
    ap.add_argument("--ladder", default="", choices=["", "F1", "F2", "F3"],
                    help="ступень лестницы признаков: F1(8) / F2(18) / F3(34). Пусто = все признаки")
    ap.add_argument("--params", default="{}", help='JSON, напр. \'{"horizon":24}\'')
    ap.add_argument("--sw-mult", type=float, default=SW_MULT,
                    help="множитель sample_weight на барах креста (режим allbars)")
    ap.add_argument("--is-start", default="2023-01-01",
                    help="начало окна разработки; 2022-01-01 использует догруженную историю")
    ap.add_argument("--oos", action="store_true", help="⚠️ открыть OOS 2026 — только в финале")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    df = _load()
    mask = cross_mask(df).fillna(False)
    X, _ = build_all_groups(df, args.groups.split(","))
    if args.ablate:
        if args.ablate not in BLOCKS:
            raise SystemExit(f"неизвестный блок: {args.ablate}; доступны {BLOCKS}")
        drop = [c for c in X.columns if _block_of(c) == args.ablate]
        X = X.drop(columns=drop)
        print(f"Ablation: убран блок '{args.ablate}' — {len(drop)} признаков")
    if args.ladder:
        cols = [c for c in LADDER[args.ladder] if c in X.columns]
        missing = set(LADDER[args.ladder]) - set(cols)
        if missing:
            raise SystemExit(f"нет колонок: {sorted(missing)}")
        X = X[cols]
    params = json.loads(args.params)

    print(f"Данные: {df.index.min().date()} … {df.index.max().date()} ({len(df)} баров)")
    print(f"Крестов всего: {int(mask.sum())} | признаков: {X.shape[1]}"
          f"{' (ступень ' + args.ladder + ')' if args.ladder else ''} | режим: {args.regime}"
          f" | OOS: {'ОТКРЫТ' if args.oos else 'закрыт'}\n")

    rows = []
    for t in args.targets.split(","):
        r = screen(t.strip(), params, X, df, mask, args.regime, args.oos, args.sw_mult,
                   pd.Timestamp(args.is_start, tz='UTC'))
        rows.append(r)
        print(f"{r['target']:26s} {r['verdict']:10s} IC={r.get('IC')} "
              f"IC|вола={r.get('IC_partial_vol')} "
              f"пол={r.get('floor_p95')} тривиал={r.get('trivial_max')} "
              f"N={r.get('n_events_test')} фолдов={r.get('n_folds')} "
              f"строк_train={r.get('train_rows_median')}")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        print(f"\nсохранено: {args.out}")


if __name__ == "__main__":
    main()
