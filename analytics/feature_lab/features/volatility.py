"""
Группа volatility: ATR / Bollinger / реализованная волатильность / Parkinson.

✅ ПРЕДСКАЗАТЕЛЬ atr_ratio (исследование DT-A, 2026-06, журнал PPRFreqAI_1h_ATR_DT_A.md):
   кросс-парно сильнейшая группа для таргета atr_ratio (vol-режим) — присутствие 5/5 пар.
   Топ-фичи: atr_ratio_200, bb_width_20, realized_vol_30/10, gk_vol_10. Где применять:
   atr_ratio как ВТОРОЙ таргет DT-A предсказуем IC≈0.51 и используется ИНВЕРТИРОВАННО
   (entry-гейт сжатия `dt_max_vol_expand≈−0.05`) → DD÷2.6, Calmar ×2.1. NB: добавление этой
   группы в фичсет поверх impulse-25+time поднимает t1(atr_ratio) 0.51→0.57, но роняет
   t0(направление) 0.18→0.16 (effective-N) — для DT-A её в базу НЕ добавляли.
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

GROUP = "volatility"


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # ATR относительный (натральная волатильность)
    for p in [7, 14, 28]:
        atr = ta.atr(df["high"], df["low"], df["close"], length=p)
        out[f"atr_{p}"] = atr / df["close"]

    # Bollinger Bands — ширина и позиция
    for p in [20, 50]:
        bb = ta.bbands(df["close"], length=p)
        if bb is not None and not bb.empty:
            lower, mid, upper = bb.iloc[:, 0], bb.iloc[:, 1], bb.iloc[:, 2]
            out[f"bb_width_{p}"] = (upper - lower) / df["close"]
            rng = (upper - lower).replace(0, np.nan)
            out[f"bb_pos_{p}"] = (df["close"] - lower) / rng

    # Реализованная волатильность returns
    ret = df["close"].pct_change()
    for p in [10, 30, 60]:
        out[f"realized_vol_{p}"] = ret.rolling(p).std()

    # Parkinson volatility (high/low range, не зависит от close)
    log_hl = np.log(df["high"] / df["low"])
    for p in [10, 30]:
        out[f"parkinson_{p}"] = np.sqrt((log_hl ** 2).rolling(p).mean() / (4 * np.log(2)))

    # Garman-Klass estimator
    log_hl_sq = 0.5 * np.log(df["high"] / df["low"]) ** 2
    log_co_sq = (2 * np.log(2) - 1) * np.log(df["close"] / df["open"]) ** 2
    gk = log_hl_sq - log_co_sq
    for p in [10, 30]:
        out[f"gk_vol_{p}"] = np.sqrt(gk.rolling(p).mean())

    # ATR ratio: текущая волатильность vs долгосрочная
    # Показывает расширение/сжатие волатильности относительно нормы
    atr14 = ta.atr(df["high"], df["low"], df["close"], length=14)
    for long_p in [50, 100, 200]:
        atr_long = ta.atr(df["high"], df["low"], df["close"], length=long_p)
        out[f"atr_ratio_{long_p}"] = (atr14 / atr_long.replace(0, np.nan)).clip(0.1, 10.0)

    # ── squeeze/percentile-якоря (ETH_Solo 2026-07, Пакет D) ──────────────────
    # Короткий ATR — для таргетов горизонта 3-5h (сетка p>=7 короткий режим не видит)
    atr3 = ta.atr(df["high"], df["low"], df["close"], length=3)
    out["atr_3"] = atr3 / df["close"]
    # Перцентиль текущей волатильности в окне 200 — «тривиальный якорь», который
    # РЕАЛЬНО переносится на OOS (тавтология-аудит atr_ratio: |IC| 0.51 IS / 0.44 OOS)
    hl_mean14 = ((df["high"] - df["low"]) / df["close"]).rolling(14).mean()
    out["vol_percentile_200"] = hl_mean14.rolling(200, min_periods=100).rank(pct=True)
    # Возраст сжатия/расширения: длина текущей серии bb_width_20 в нижнем/верхнем
    # квинтиле (окно 200), clip 96 баров, нормировка в [0,1] — для squeeze-сетапов
    bbw = out.get("bb_width_20")
    if bbw is not None:
        q20 = bbw.rolling(200, min_periods=100).quantile(0.2)
        q80 = bbw.rolling(200, min_periods=100).quantile(0.8)
        in_squeeze = (bbw < q20).astype(int)
        in_expand = (bbw > q80).astype(int)
        sq_grp = (in_squeeze != in_squeeze.shift()).cumsum()
        out["squeeze_age_96"] = in_squeeze.groupby(sq_grp).cumsum().clip(0, 96) / 96.0
        ex_grp = (in_expand != in_expand.shift()).cumsum()
        out["expansion_age_96"] = in_expand.groupby(ex_grp).cumsum().clip(0, 96) / 96.0

    return out
