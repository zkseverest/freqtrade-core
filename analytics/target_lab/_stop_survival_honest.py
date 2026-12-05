"""
Честный скрин V4b: переотбор фич ВНУТРИ фолда + block-shuffle null (валидирует ленивый гейт V4).

Отличия от _stop_survival_setscreen (ленивого):
  1. Отбор фич (top-K=60 по |Spearman IC|) считается ТОЛЬКО на train-периоде фолда:
       P1: отбор+обучение на 2024        → тест 2025
       P2: отбор+обучение на 2024+2025   → тест 2026-H1
     Утечки отбора нет: тестовые периоды не участвуют ни в отборе, ни в обучении.
  2. Пол = block-shuffle y_train (блоки 48 баров, сохраняют автокорреляцию перекрывающихся окон)
     × 3 сида, причём ПЕРЕОТБОР выполняется и внутри null → пол включает инфляцию отбора.
  3. Ячейки: short — дефолт (off0.1/cap48) ×6 пар (пере-адъюдикация кандидатов V4);
     long — свип offset{0,0.1,0.25} × cap{24,48,96} ×6 пар (поиск робастной ЗОНЫ по требованию
     портфеля: лонг обязателен). ⚠️ 54 лонг-ячейки → мультитест: кандидат = зона соседних
     вариантов, не одиночный пик.

Вердикт — screen_v2._verdict (перенос на оба периода + model > trivial+0.05).
Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._stop_survival_honest [short]
  без аргумента — дефолт-short + лонг-свип 3×3;  аргумент `short` — симметричный шорт-свип 3×3.
"""
from __future__ import annotations

import pkgutil
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import XGBRegressor

import feature_lab.features as FLF
from feature_lab.core.pipeline import build_all_groups
from target_lab.core.data import load_feather
from target_lab.screen_v2 import (
    P1_TRAIN, P1_TEST, P2_TRAIN, P2_TEST, _anchors, _slice, _trivial_ic, _verdict,
)
from target_lab.targets import stop_survival as mod

USERDATA = "/home/dev/trade/user-data-ai"
TR = "20240101-20260701"
PAIRS = ["ETH/USDT:USDT", "AAVE/USDT:USDT", "XMR/USDT:USDT",
         "XRP/USDT:USDT", "SUI/USDT:USDT", "BCH/USDT:USDT"]
TOPK = 60          # top-K фич по |train-IC| — правило отбора внутри фолда
SEEDS = (11, 22, 33)
BLOCK = 48         # длина блока shuffle = максимальное перекрытие окон таргета
RR = 2.0

# Прод-пространство фич: 20 FL-групп, реально доступных движку CLSFreqAI (_FL_REGISTRY).
# БЕЗ hmm (C1 global-fit lookahead — SCREENING ONLY), event_calendar, tsmom_slow, orderflow и пр.
PROD_GROUPS = [
    "divergence", "ichimoku", "impulse", "levels", "macd_extended",
    "microstructure", "momentum", "multi_timeframe", "prediction_proxy", "regime",
    "returns", "sequence_patterns", "smart_money", "speed", "strategy_metrics",
    "swing_position", "time_features", "trend", "volatility", "volume",
]
# Зоны V4b на пере-адъюдикацию в прод-пространстве: пара → направление (полный свип 3×3)
PROD_CELLS = {"AAVE/USDT:USDT": "long", "ETH/USDT:USDT": "short", "XMR/USDT:USDT": "short"}

# Режимы (argv[1]): дефолт — short-дефолт + long-свип 3×3; `short` — шорт-свип 3×3;
# `prod` — пере-адъюдикация зон {AAVE long, ETH short, XMR short} в прод-пространстве фич.
MODE = sys.argv[1] if len(sys.argv) > 1 else "default"
if MODE == "short":
    CELLS: list[tuple[str, float, int]] = [
        ("short", o, h) for o in (0.0, 0.1, 0.25) for h in (24, 48, 96)
    ]
elif MODE == "prod":
    CELLS = []  # строится per-pair в main() из PROD_CELLS
else:
    CELLS = [("short", 0.1, 48)] + [
        ("long", o, h) for o in (0.0, 0.1, 0.25) for h in (24, 48, 96)
    ]


def spearman_batch(X: pd.DataFrame, y: pd.Series, rows: pd.Series) -> pd.Series:
    """Spearman IC всех колонок с y на подмножестве строк (ранги → Pearson corrwith).
    NaN фич обрабатываются pairwise-приближённо (ранг по своим non-NaN) — единообразно
    для real и null проходов, на отбор top-K влияет одинаково."""
    m = rows & y.notna()
    if int(m.sum()) < 300:
        return pd.Series(np.nan, index=X.columns)
    return X.loc[m].rank().corrwith(y.loc[m].rank())


def block_shuffle(y: pd.Series, rows: pd.Series, rng: np.random.Generator) -> pd.Series:
    """Перемешивание y на строках rows блоками BLOCK (сохраняет локальную автокорреляцию)."""
    ys = y.copy()
    pos = ys.index[rows & ys.notna()]
    v = ys.loc[pos].values.copy()
    nb = int(np.ceil(len(v) / BLOCK))
    chunks = [v[b * BLOCK:(b + 1) * BLOCK] for b in rng.permutation(nb)]
    ys.loc[pos] = np.concatenate(chunks)[: len(v)]
    return ys


def fold_ic(X: pd.DataFrame, y: pd.Series, tr_m: pd.Series, te_m: pd.Series,
            horizon: int, shuffle_rng: np.random.Generator | None = None) -> tuple[float, int]:
    """Один честный фолд: top-K отбор на train → XGB → IC на test. shuffle_rng → null-проход."""
    y_tr = block_shuffle(y, tr_m, shuffle_rng) if shuffle_rng is not None else y
    ic_tr = spearman_batch(X, y_tr, tr_m)
    sel = ic_tr.abs().sort_values(ascending=False).head(TOPK).index.tolist()
    if not sel:
        return float("nan"), 0

    tr_idx = X.index[tr_m & y_tr.notna()]
    if len(tr_idx) > horizon:
        tr_idx = tr_idx[:-horizon]          # anti overlap-leak на границе train/test
    te_idx = X.index[te_m & y.notna()]
    if len(tr_idx) < 300 or len(te_idx) < 100:
        return float("nan"), len(sel)

    mdl = XGBRegressor(n_estimators=200, max_depth=4, subsample=0.8,
                       colsample_bytree=0.8, learning_rate=0.05, tree_method="hist",
                       random_state=42, n_jobs=4, verbosity=0)
    mdl.fit(X.loc[tr_idx, sel], y_tr.loc[tr_idx])
    pred = mdl.predict(X.loc[te_idx, sel])
    ic = spearmanr(pred, y.loc[te_idx].values).correlation
    return (float(ic) if ic == ic else float("nan")), len(sel)


ALL_GROUPS = sorted(m.name for m in pkgutil.iter_modules(FLF.__path__)
                    if not m.name.startswith("_"))


def main() -> None:
    print(f"\n### STOP-SURVIVAL · ЧЕСТНЫЙ СКРИН V4b · переотбор top-{TOPK} в фолде · "
          f"block-shuffle({BLOCK})×{len(SEEDS)} с переотбором · {TR}")
    print("### short: дефолт (пере-адъюдикация V4) | long: свип offset×cap (зона, не пик)")
    hdr = (f"{'пара':<6}{'напр':<6}{'off':>5}{'cap':>4}{'IC25':>8}{'IC26':>8}"
           f"{'floor':>7}{'triv25':>8}{'triv26':>8}{'якорь':>12}  вердикт")
    print(hdr); print("-" * len(hdr))

    pairs = list(PROD_CELLS) if MODE == "prod" else PAIRS
    groups = PROD_GROUPS if MODE == "prod" else ALL_GROUPS
    for pair in pairs:
        plabel = pair.split("/")[0]
        df = load_feather(USERDATA, "binance", pair, "1h", "futures", TR)
        idx = df.index
        raw, _ = build_all_groups(df, groups)
        X = raw.replace([np.inf, -np.inf], np.nan)
        p1_tr, p1_te = _slice(idx, *P1_TRAIN), _slice(idx, *P1_TEST)
        p2_tr, p2_te = _slice(idx, *P2_TRAIN), _slice(idx, *P2_TEST)

        cells = ([(PROD_CELLS[pair], o, h) for o in (0.0, 0.1, 0.25) for h in (24, 48, 96)]
                 if MODE == "prod" else CELLS)
        for d, off, cap in cells:
            y = mod.compute(df, direction=d, mode="margin",
                            offset_k=off, horizon=cap, rr=RR)
            anchors = _anchors(df, mod, cap)
            try:
                anchors["ref"] = mod.reference_feature(df, direction=d, offset_k=off)
            except Exception:
                pass
            triv1, a1 = _trivial_ic(anchors, y, p1_te)
            triv2, a2 = _trivial_ic(anchors, y, p2_te)
            anchor = a1 if triv1 >= triv2 else a2

            ic1, _ = fold_ic(X, y, p1_tr, p1_te, cap)
            ic2, _ = fold_ic(X, y, p2_tr, p2_te, cap)
            nulls = [fold_ic(X, y, p2_tr, p2_te, cap,
                             shuffle_rng=np.random.default_rng(s))[0] for s in SEEDS]
            nulls = [x for x in nulls if x == x]
            floor = float(np.percentile(nulls, 95)) if nulls else float("nan")

            verd = _verdict(ic1, ic2, floor, triv1, triv2)
            print(f"{plabel:<6}{d:<6}{off:>5.2f}{cap:>4}{ic1:>8.3f}{ic2:>8.3f}"
                  f"{floor:>7.3f}{triv1:>8.3f}{triv2:>8.3f}{anchor:>12}  {verd}", flush=True)
        print("-" * len(hdr))
    print("SCREEN_COMPLETE")


if __name__ == "__main__":
    main()
