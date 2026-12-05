"""Отбор признаков Stage-1 (режим-голова `&-regime`) для КАСКАДНОЙ ветки long-only (ETH 1h).

Зачем отдельный отбор: в каскаде Ур.1 предсказывает НЕ исход сделки, а персистентность режима
(`&-regime`), и его OOF-предсказание идёт фичей в Ур.2. Двусторонний лидер отбирал s1_features
на ВСЕХ барах (long+short). Для long-only ветки режим-голова должна отбираться на ТЕХ ЖЕ барах,
на которых она будет работать, — на long-гейтах Ишимоку.

Метод (1:1 с методикой журнала, §«отбор признаков»):
  • признаки — из реестра fl_*-модулей движка (те же имена `{group}__{col}`, что понимает конфиг);
  • таргет `&-regime` — порт формулы движка (доля следующих horizon баров, где знак EMA50−EMA200
    сохраняется), с NaN-хвостом; horizon = dt_params.horizon = 72;
  • оценка — Spearman IC на long-гейт барах, ОТДЕЛЬНО 2024 и 2025; 2026 не участвует НИКОГДА
    (это holdout);
  • отбор: знак IC совпадает в оба года И min(|IC|) >= shuffle-пол (p95 |IC| при перемешанном
    таргете, 3 сида);
  • DIRTY-фильтр: признаки, отобранные с участием SOL-сделок или 2026H1, исключены (аудит
    загрязнения, Этап 19);
  • мультиколлинеарность: |corr| > 0.9 → остаётся признак с большим min(|IC|);
  • бюджет — 15 признаков (как у двустороннего лидера, для сопоставимости).

Запуск: cd /home/dev/trade && python3 user-data-ai/scripts/eth_long_s1_regime_select.py
Выход:  user-data-ai/artifacts/long_s1/  (CSV полной таблицы, CSV кандидатов, JSON итога)
"""
from __future__ import annotations

import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Пути переопределяются окружением: локально — репозиторий, на VPS-2 — внутри контейнера
# (/freqtrade/user_data/...). Полные данные 2023+ есть только на VPS-2.
STRAT_DIR = os.environ.get("S1_STRAT_DIR", "/home/dev/trade/user-data-ai/strategies")
DATA = os.environ.get(
    "S1_DATA", "/home/dev/trade/user_data/data/binance/futures/ETH_USDT_USDT-1h-futures.feather")
OUT_DIR = os.environ.get("S1_OUT", "/home/dev/trade/user-data-ai/artifacts/long_s1")

sys.path.insert(0, STRAT_DIR)
import fl_divergence, fl_ichimoku, fl_ichimoku_ext, fl_impulse, fl_interactions, fl_levels  # noqa: E402
import fl_macd_extended, fl_microstructure, fl_momentum, fl_multi_timeframe  # noqa: E402
import fl_prediction_proxy, fl_regime, fl_returns, fl_sequence_patterns, fl_smart_money  # noqa: E402
import fl_speed, fl_strategy_metrics, fl_swing_position, fl_time_features, fl_trend  # noqa: E402
import fl_volatility, fl_volume  # noqa: E402

_FL_MODULES = [
    fl_divergence, fl_ichimoku, fl_ichimoku_ext, fl_impulse, fl_interactions, fl_levels,
    fl_macd_extended, fl_microstructure, fl_momentum, fl_multi_timeframe, fl_prediction_proxy,
    fl_regime, fl_returns, fl_sequence_patterns, fl_smart_money, fl_speed, fl_strategy_metrics,
    fl_swing_position, fl_time_features, fl_trend, fl_volatility, fl_volume,
]
_REGISTRY = {m.GROUP: m.build for m in _FL_MODULES}

# Параметры таргета — 1:1 с dt_params лидера ichimoku1h_rr25a_solo
HORIZON = 72
EMA_FAST = 50
EMA_SLOW = 200
BUDGET = 15
CORR_MAX = 0.9

# Загрязнённые признаки (аудит Этапа 19): отобраны с участием SOL-сделок либо 2026H1-holdout.
# Именной список — то, что реально всплыло в отборе long-меты.
DIRTY = {
    "interactions__i_sol_chop_dow",
    "interactions__i_sol_chop_dow_c",
    "interactions__i_energy_dead",
    "interactions__i2_compression_adx",
    "interactions__i2_dom_atrratio",
    "interactions__i2_kurtcalm_cvd",
}

# Правило шире именного списка (уточнено 2026-07-22 при отборе short-ветки): ВСЯ группа
# `interactions` происходит из отборов, видевших 2026H1 — волна `i2_*` отбиралась по таблице IC
# за 2024/2025/2026H1, а интеракции Этапа 10 и бинарные карманы — из дерева на 2024–2026
# (зафиксировано в докстринге `fl_interactions.py`). В Этапе 19 удалялись только те `i2_*`,
# что прошли фильтр long-меты, но по смыслу правило распространяется на всю группу.
# Исключение — признаки `i_clong_*`: они построены под строгим критерием (IC 2024/2025,
# 2026H1 не участвовал).
DIRTY_PREFIX = "interactions__"
DIRTY_ALLOW = ("interactions__i_clong_",)


def is_dirty(feature: str) -> bool:
    """Загрязнён ли признак: именной список ИЛИ группа interactions вне белого списка."""
    if feature in DIRTY:
        return True
    return feature.startswith(DIRTY_PREFIX) and not feature.startswith(DIRTY_ALLOW)


def ichimoku_gate_long(df: pd.DataFrame) -> pd.Series:
    """Классический long-гейт Ишимоку — порт `_ichimoku_gates` движка (1:1)."""
    h, l, c = df["high"], df["low"], df["close"]
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2.0
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2.0
    senkou_a = (tenkan + kijun) / 2.0
    senkou_b = (h.rolling(52).max() + l.rolling(52).min()) / 2.0
    cloud_top = pd.concat([senkou_a.shift(26), senkou_b.shift(26)], axis=1).max(axis=1)
    return (c > cloud_top) & (tenkan > kijun) & (c > c.shift(26))


def ichimoku_gate_short(df: pd.DataFrame) -> pd.Series:
    """Классический short-гейт Ишимоку — порт `_ichimoku_gates` движка (1:1), зеркало long."""
    h, l, c = df["high"], df["low"], df["close"]
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2.0
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2.0
    senkou_a = (tenkan + kijun) / 2.0
    senkou_b = (h.rolling(52).max() + l.rolling(52).min()) / 2.0
    cloud_bot = pd.concat([senkou_a.shift(26), senkou_b.shift(26)], axis=1).min(axis=1)
    return (c < cloud_bot) & (tenkan < kijun) & (c < c.shift(26))


def gate_for(side: str, df: pd.DataFrame) -> pd.Series:
    """Гейт стороны: 'long' | 'short'."""
    return ichimoku_gate_long(df) if side == "long" else ichimoku_gate_short(df)


def regime_label(df: pd.DataFrame, horizon: int = HORIZON) -> pd.Series:
    """`&-regime` — порт движка: доля следующих N баров с тем же знаком EMA_fast−EMA_slow."""
    c = df["close"]
    ef = c.ewm(span=EMA_FAST, adjust=False).mean()
    es = c.ewm(span=EMA_SLOW, adjust=False).mean()
    trend_sign = np.sign(ef - es)
    same = pd.Series(0.0, index=df.index)
    for k in range(1, horizon + 1):
        same = same + (trend_sign.shift(-k) == trend_sign).astype(float)
    out = (same / horizon).astype("float64")
    out.iloc[-horizon:] = np.nan  # хвост без полного окна (фикс аудита R2)
    return out


def build_features(src: pd.DataFrame) -> pd.DataFrame:
    """Считает все группы реестра, имена — `{group}__{col}` (как в конфиге freqai.feature_keep)."""
    out = {}
    for g, build in sorted(_REGISTRY.items()):
        try:
            feats = build(src.copy())
        except Exception as exc:  # группа может требовать недоступных данных
            print(f"  [skip] {g}: {exc}")
            continue
        for col in feats.columns:
            s = feats[col].replace([np.inf, -np.inf], np.nan)
            out[f"{g}__{col}"] = s.astype("float64")
        print(f"  [ok]   {g}: {feats.shape[1]}")
    return pd.DataFrame(out, index=src.index)


def ic(x: pd.Series, y: pd.Series) -> float:
    """Spearman IC; NaN-безопасно, требует >=100 наблюдений и ненулевой дисперсии."""
    m = x.notna() & y.notna()
    if m.sum() < 100 or x[m].nunique() < 3:
        return np.nan
    r = spearmanr(x[m], y[m]).correlation
    return float(r) if r is not None and np.isfinite(r) else np.nan


def shuffle_floor(feats: pd.DataFrame, y: pd.Series, seeds=(11, 22, 33)) -> float:
    """Пол значимости: p95 |IC| при перемешанном таргете (та же схема, те же бары)."""
    vals = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        y_sh = pd.Series(rng.permutation(y.to_numpy(copy=True)), index=y.index)
        for col in feats.columns:
            v = ic(feats[col], y_sh)
            if np.isfinite(v):
                vals.append(abs(v))
    return float(np.percentile(vals, 95)) if vals else 0.0


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_feather(DATA)
    df.index = pd.DatetimeIndex(df["date"])
    print(f"данные: {df.index[0]} … {df.index[-1]}  n={len(df)}")

    print("сборка групп фич:")
    X = build_features(df[["date", "open", "high", "low", "close", "volume"]].copy())
    y = regime_label(df)
    gate = ichimoku_gate_long(df).fillna(False)
    print(f"фич всего: {X.shape[1]}; long-гейт баров: {int(gate.sum())}")

    per = {}
    for tag, a, b in (("2024", "2024-01-01", "2025-01-01"),
                      ("2025", "2025-01-01", "2026-01-01")):
        m = gate & (X.index >= a) & (X.index < b) & y.notna()
        per[tag] = (X[m], y[m])
        print(f"  {tag}: long-баров с меткой = {int(m.sum())}")

    rows = []
    for col in X.columns:
        r = {"feature": col}
        for tag in ("2024", "2025"):
            Xy, yy = per[tag]
            r[f"ic_{tag}"] = ic(Xy[col], yy)
            r[f"n_{tag}"] = int(len(yy))
        rows.append(r)
    res = pd.DataFrame(rows)
    res["sign_stable"] = np.sign(res["ic_2024"]) == np.sign(res["ic_2025"])
    res["min_abs"] = res[["ic_2024", "ic_2025"]].abs().min(axis=1)
    res["mean_ic"] = res[["ic_2024", "ic_2025"]].mean(axis=1)
    res = res.dropna(subset=["ic_2024", "ic_2025"]).sort_values("min_abs", ascending=False)
    res.to_csv(f"{OUT_DIR}/s1_regime_ic_all.csv", index=False)

    floors = {t: shuffle_floor(per[t][0].sample(n=min(60, per[t][0].shape[1]), axis=1,
                                                random_state=7), per[t][1])
              for t in ("2024", "2025")}
    floor = max(floors.values())
    print(f"shuffle-пол: 2024={floors['2024']:.4f} 2025={floors['2025']:.4f} → порог {floor:.4f}")

    cand = res[res["sign_stable"] & (res["min_abs"] >= floor)]
    cand = cand[~cand["feature"].map(is_dirty)]
    cand.to_csv(f"{OUT_DIR}/s1_regime_ic_candidates.csv", index=False)
    print(f"кандидатов после знака+пола+DIRTY: {len(cand)}")

    # мультиколлинеарность на объединённом train (2024+2025), жадно по убыванию min_abs
    Xall = pd.concat([per["2024"][0], per["2025"][0]])
    keep: list = []
    for f in cand["feature"]:
        if len(keep) >= BUDGET:
            break
        if any(abs(Xall[f].corr(Xall[k], method="spearman") or 0) > CORR_MAX for k in keep):
            continue
        keep.append(f)

    with open(f"{OUT_DIR}/s1_features_long.json", "w") as fh:
        json.dump(keep, fh, indent=1, ensure_ascii=False)
    print(f"\nS1 long ({len(keep)}):")
    for f in keep:
        row = cand[cand["feature"] == f].iloc[0]
        print(f"  {f:52s} IC24={row['ic_2024']:+.3f} IC25={row['ic_2025']:+.3f}")


if __name__ == "__main__":
    main()
