"""
SCREEN V2 — единый честный скрин таргетов (замена naive-скрина как гейта).

Причина создания (2026-07-03, ETH_Solo): naive-IC (одна reference-фича) систематически
нерепрезентативен к post-train IC — ложноположителен на артефактах (signed_abs_return 0.725,
ema_slope 0.638, funding 0.59) и ложноотрицателен на мультивариативных метках
(forward_sharpe −0.04→PROD 0.109; excursion −0.07→0.118 IS≈OOS). `_eth_model_ic` тоже
не гейт: median TSCV-фолдов завышает (log_return), нет OOS-переноса, нет тавтологии.

Что считает ЗА ОДИН прогон на таргет (кодирует все уроки ETH_Solo):
  1. MODEL-IC честный forward (нет median фолдов, предсказание НЕВИДАННОГО периода):
       P1: train 2024        → test 2025 (весь год)
       P2: train 2024+2025   → test 2026-H1
     (train обрезается на horizon баров до границы — anti overlap-leak)
  2. shuffle-пол (та же схема, y_train перемешан, seed 11/22/33 → p95)
  3. ТАВТОЛОГИЯ-батарея: |IC| reference-фичи модуля + универсальные якоря
     (past_ret_H, vol_percentile_200, C1_pos, atr_pct) на каждом test-периоде.
     trivial = max по батарее. Модель ≈ trivial → метка = геометрия/якорь, ML не нужен.
  4. ВЕРДИКТ:
       NOISE        — обе IC ≤ пол
       NO-TRANSFER  — сигнал только 2025 (in-sample-переобучение, класс fwd_sharpe)
       UNSTABLE     — сигнал только 2026 (режимно-условно, класс prediction_proxy)
       ANCHOR       — переносится, но model − trivial < 0.05 (класс atr_ratio/extrema)
       CANDIDATE    — переносится И model > trivial + 0.05 (то, что ищем)

✅ ВАЛИДАЦИЯ ПРОТИВ FreqAI-ПАЙПЛАЙНА (12 таргетов с известным PROD-исходом, 2026-07-03):
11/12 точных совпадений вердикта + 1 нюанс. CANDIDATE: atr_ratio 0.62/0.67, rvr 0.61/0.61,
parkinson 0.60/0.60, bb_width 0.66/0.67, excursion 0.09/0.18 (все переносились в PROD);
ANCHOR: extrema 0.60≈0.565 past_ret (PROD: геометрия roc 0.54≈ML), ppr 0.42≈0.475 c1_pos;
NOISE/NO-TRANSFER: fs, triple_barrier, dual_barrier, atr_hit_21 (все ✗ в PROD).
Нюанс: dual_barrier_atr_norm → ANCHOR (atr_pct 0.19≈модель) при PROD ✗ — практический
вывод тот же (ML-эджа нет). ГРУППОВОЙ уровень (atr_ratio, 8 групп): Spearman ранжирования
screen↔PROD 0.881 (IS) / 0.762 (OOS), Pearson 0.944/0.826 — скрин воспроизводит
ранжирование групп walk-forward.

⚠️ ИНТЕРПРЕТАЦИЯ ANCHOR НА ЗНАКОВОМ ТАРГЕТЕ (класс dual_barrier_atr_norm): IC создаёт
НОРМИРОВОЧНЫЙ/величинный якорь (÷ATR, |net|=волатильность), НЕ знак — это НЕ торговый
сигнал направления. «Торговать якорь правилом» применимо только к безнаковым/геометрическим.
⚠️ Скрин чуть завышает абсолютный IC vs walk-forward (один фит на 1-2 года трейна без
14-дневного retrain) — сравнивать РАНЖИРОВАНИЕ и вердикт, не абсолютные значения.

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab.screen_v2 [t1 t2 ...]
Без аргументов — дефолтный список (новые T22-T25 + реперы с известной правдой).
Маскированные таргеты (T25 meta_rule_outcome): NaN вне маски → оценка автоматически
только на сигнальных барах (dropna).
"""
from __future__ import annotations

import importlib
import inspect
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import XGBRegressor

from feature_lab.core.pipeline import build_all_groups
from target_lab._eth_solo_screen import DEF  # словарь дефолтов параметров по имени
from target_lab.core.data import load_feather

USERDATA = "/home/dev/trade/user-data-ai"
PAIR = "ETH/USDT:USDT"
TR = "20240101-20260630"

# Робастный скрин-набор групп (по матрице §6.1: покрывает vol/time/геометрию/направление)
GROUPS = ["momentum", "volatility", "time_features", "impulse", "levels",
          "multi_timeframe", "returns", "microstructure"]

# Дефолтный список: новые path/meta-таргеты + реперы с известным PROD-исходом
DEFAULT_TARGETS = [
    "fwd_ret_skipfirst", "path_asymmetry", "traj_slope_short", "meta_rule_outcome",
    "atr_ratio", "forward_sharpe", "triple_barrier", "ppr_native_structural",
]

P1_TRAIN = ("2024-01-01", "2025-01-01")
P1_TEST = ("2025-01-01", "2026-01-01")
P2_TRAIN = ("2024-01-01", "2026-01-01")
P2_TEST = ("2026-01-01", "2026-07-01")

FLOOR_MARGIN = 0.02   # сигнал = IC > пол + margin
TRIVIAL_MARGIN = 0.05  # CANDIDATE = model > trivial + margin


def _build_params(fn) -> dict:
    """Параметры compute(): дефолты модуля приоритетны, обязательные — из DEF."""
    params: dict = {}
    for name, p in inspect.signature(fn).parameters.items():
        if name in ("df", "kwargs", "args") or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.default is not inspect._empty:
            continue  # у модуля есть дефолт — уважаем его (кодирует замысел горизонта)
        params[name] = DEF.get(name, 24 if name == "horizon" else None)
    return params


def _horizon_of(mod) -> int:
    """Горизонт таргета из сигнатуры compute (default) — для gap и якоря past_ret_H."""
    sig = inspect.signature(mod.compute)
    p = sig.parameters.get("horizon")
    if p is not None and p.default is not inspect._empty:
        return int(p.default)
    # таргеты без horizon (extrema: order) — горизонт ≈ order (для якоря past_ret_H и gap)
    p = sig.parameters.get("order")
    if p is not None:
        return int(p.default) if p.default is not inspect._empty else int(DEF.get("order", 12))
    return int(DEF.get("horizon", 24))


def _anchors(df: pd.DataFrame, mod, horizon: int) -> dict[str, pd.Series]:
    """Тавтология-батарея: reference модуля + универсальные past-only якоря."""
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().replace(0, np.nan)
    out: dict[str, pd.Series] = {}
    # reference модуля (если есть)
    if hasattr(mod, "reference_feature"):
        try:
            rp = {k: v for k, v in _build_params(mod.reference_feature).items()}
            out["ref"] = mod.reference_feature(df, **rp)
        except Exception:
            pass
    out["past_ret_H"] = (c / c.shift(horizon) - 1.0) / (atr / c)           # прошлый ход (ловит extrema/roc)
    hl14 = ((h - l) / c).rolling(14).mean()
    out["vol_pct_200"] = hl14.rolling(200, min_periods=100).rank(pct=True)  # vol-якорь (ловит atr_ratio)
    ph, pl = h.shift(1), l.shift(1)
    out["c1_pos"] = ((c - pl) / (ph - pl).replace(0, np.nan) - 0.5)         # структурный якорь (ловит ppr)
    out["atr_pct"] = atr / c
    return out


def _slice(idx: pd.DatetimeIndex, a: str, b: str) -> pd.Series:
    return pd.Series((idx >= a) & (idx < b), index=idx)


def _fit_ic(X: pd.DataFrame, y: pd.Series, train_m: pd.Series, test_m: pd.Series,
            horizon: int, shuffle_seed: int | None = None) -> float:
    """Один честный forward-фит: обучение на train (минус хвост horizon), Spearman на ВСЁМ test."""
    ok = y.notna()
    tr_idx = X.index[train_m & ok]
    if len(tr_idx) > horizon:
        tr_idx = tr_idx[:-horizon]  # anti overlap-leak на границе
    te_idx = X.index[test_m & ok]
    if len(tr_idx) < 300 or len(te_idx) < 100:
        return float("nan")
    y_tr = y.loc[tr_idx].values.astype(float).copy()
    if shuffle_seed is not None:
        np.random.default_rng(shuffle_seed).shuffle(y_tr)
    mdl = XGBRegressor(n_estimators=200, max_depth=4, subsample=0.8,
                       colsample_bytree=0.8, learning_rate=0.05, tree_method="hist",
                       random_state=42, n_jobs=4, verbosity=0)
    mdl.fit(X.loc[tr_idx], y_tr)
    pred = mdl.predict(X.loc[te_idx])
    ic = spearmanr(pred, y.loc[te_idx].values).correlation
    return float(ic) if ic == ic else float("nan")


def _trivial_ic(anchors: dict[str, pd.Series], y: pd.Series, test_m: pd.Series) -> tuple[float, str]:
    """max |IC| батареи якорей на test-периоде (+ имя якоря)."""
    best, name = 0.0, "-"
    for nm, a in anchors.items():
        m = test_m & a.notna() & y.notna()
        if m.sum() < 100:
            continue
        ic = spearmanr(a[m], y[m]).correlation
        if ic == ic and abs(ic) > best:
            best, name = abs(float(ic)), nm
    return best, name


def _verdict(ic1: float, ic2: float, floor: float,
             triv1: float, triv2: float) -> str:
    s1 = (ic1 == ic1) and ic1 > floor + FLOOR_MARGIN
    s2 = (ic2 == ic2) and ic2 > floor + FLOOR_MARGIN
    if not s1 and not s2:
        return "✗ NOISE"
    if s1 and not s2:
        return "✗ NO-TRANSFER (in-sample)"
    if s2 and not s1:
        return "⚠ UNSTABLE (только 2026, режимно)"
    if ic1 - triv1 < TRIVIAL_MARGIN and ic2 - triv2 < TRIVIAL_MARGIN:
        return "⚠ ANCHOR (тривиальный якорь ≈ модель)"
    return "✅ CANDIDATE (перенос + сверх якоря)"


def main() -> None:
    # Токены: "target" (дефолтный скрин-набор групп) ИЛИ "target@g1+g2+g3" (КОМБО-скрин:
    # обучение только на перечисленных группах — проверка курированных наборов FEATURE_SETS).
    targets = sys.argv[1:] or DEFAULT_TARGETS
    df = load_feather(USERDATA, "binance", PAIR, "1h", "futures", TR)
    _x_cache: dict[tuple, pd.DataFrame] = {}

    def get_X(groups: tuple) -> pd.DataFrame:
        if groups not in _x_cache:
            raw, _ = build_all_groups(df, list(groups))
            _x_cache[groups] = raw.replace([np.inf, -np.inf], np.nan)
        return _x_cache[groups]

    X = get_X(tuple(GROUPS))
    idx = df.index
    p1_tr, p1_te = _slice(idx, *P1_TRAIN), _slice(idx, *P1_TEST)
    p2_tr, p2_te = _slice(idx, *P2_TRAIN), _slice(idx, *P2_TEST)

    print(f"\n### SCREEN V2  ETH 1h  {TR}  rows={len(df)}  features={X.shape[1]}")
    print("### P1: train2024→test2025 | P2: train24+25→test2026H1 | пол=shuffle p95 | trivial=max(батарея якорей)")
    hdr = (f"{'target[@combo]':<42}{'H':>4}{'nф':>5}{'IC25':>8}{'IC26':>8}{'floor':>7}"
           f"{'triv25':>8}{'triv26':>8}{'якорь':>12}  вердикт")
    print(hdr)
    print("-" * len(hdr))

    for token in targets:
        try:
            name, _, gspec = token.partition("@")
            groups = tuple(gspec.split("+")) if gspec else tuple(GROUPS)
            Xt = get_X(groups)
            mod = importlib.import_module(f"target_lab.targets.{name}")
            params = _build_params(mod.compute)
            y = mod.compute(df, **params)
            horizon = _horizon_of(mod)
            anchors = _anchors(df, mod, horizon)

            ic1 = _fit_ic(Xt, y, p1_tr, p1_te, horizon)
            ic2 = _fit_ic(Xt, y, p2_tr, p2_te, horizon)
            floor = float(np.percentile(
                [_fit_ic(Xt, y, p2_tr, p2_te, horizon, shuffle_seed=s) for s in (11, 22, 33)], 95))
            triv1, a1 = _trivial_ic(anchors, y, p1_te)
            triv2, a2 = _trivial_ic(anchors, y, p2_te)
            verd = _verdict(ic1, ic2, floor, triv1, triv2)
            anchor = a1 if triv1 >= triv2 else a2
            label = token if len(token) <= 40 else token[:38] + ".."
            print(f"{label:<42}{horizon:>4}{Xt.shape[1]:>5}{ic1:>8.3f}{ic2:>8.3f}{floor:>7.3f}"
                  f"{triv1:>8.3f}{triv2:>8.3f}{anchor:>12}  {verd}")
        except Exception as ex:
            print(f"{token:<42} ERR {type(ex).__name__}: {str(ex)[:60]}")

    print("\nГейт продолжения (агент 05): CANDIDATE → Feature Lab/PROD-абляция;"
          " ANCHOR → торговать якорь правилом (ML не нужен); прочее → закрыть.")


if __name__ == "__main__":
    main()
