"""
PPRFreqAI_v15_base — базовый класс для матрицы 5 паттернов × 3 feature sets.

Подклассы переопределяют:
  PATTERN_CODE: 'ppr' | 'pin' | 'pprpin' | 'pprob' | 'all'
  FSET_CODE:    'rc' (raw_compact 10) | 're' (raw_extended ~28) | 'ga' (group_agg 20)

PCA НЕ ИСПОЛЬЗУЕТСЯ. Все feature sets — прозрачные raw/aggregated.
PPR / PinBar / OutsideBar mark колонки добавляются как фичи (с префиксом %-)
для триггера sample_weight × N в патче XGBoostRegressorMultiTarget.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR_F05_NoLA import PPRFreqAI_1h_ATR_F05_NoLA


# ── Pattern definitions (продублированы из analytics/signals/) ──────────────

def _ppr_long(df):
    h, l, c, o = df["high"], df["low"], df["close"], df["open"]
    return (
        (c.shift(1) < o.shift(1)) & (l.shift(1) < l.shift(2))
        & (c > o) & (c > h.shift(1)) & (l >= l.shift(1))
    )

def _ppr_short(df):
    h, l, c, o = df["high"], df["low"], df["close"], df["open"]
    return (
        (c.shift(1) > o.shift(1)) & (h.shift(1) > h.shift(2))
        & (c < o) & (c < l.shift(1)) & (h <= h.shift(1))
    )

def _pinbar_long(df):
    """≥2× body, ≥2× противоп. тени, body ≥ 5% свечи."""
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    body = (c - o).abs()
    bh, bl = df[["open", "close"]].max(axis=1), df[["open", "close"]].min(axis=1)
    upper, lower = h - bh, bl - l
    rng = (h - l).replace(0, np.nan)
    return (
        (body > 0) & (lower >= 2.0 * body) & (lower >= 2.0 * upper)
        & ((body / rng) >= 0.05)
    ).fillna(False)

def _pinbar_short(df):
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    body = (c - o).abs()
    bh, bl = df[["open", "close"]].max(axis=1), df[["open", "close"]].min(axis=1)
    upper, lower = h - bh, bl - l
    rng = (h - l).replace(0, np.nan)
    return (
        (body > 0) & (upper >= 2.0 * body) & (upper >= 2.0 * lower)
        & ((body / rng) >= 0.05)
    ).fillna(False)

def _ob_long(df):
    h, l, c = df["high"], df["low"], df["close"]
    return (h > h.shift(1)) & (l < l.shift(1)) & (c > h.shift(1))

def _ob_short(df):
    h, l, c = df["high"], df["low"], df["close"]
    return (h > h.shift(1)) & (l < l.shift(1)) & (c < l.shift(1))


# ── Helpers ──────────────────────────────────────────────────────────────────

EPS = 1e-9


def _resample_d_shifted(df: DataFrame) -> DataFrame:
    """Дневной ресэмплинг с shift(1) — защита от lookahead."""
    return (
        df[["date", "open", "high", "low", "close", "volume"]]
        .set_index("date")
        .resample("D")
        .agg({"open": "first", "high": "max", "low": "min",
              "close": "last", "volume": "sum"})
        .dropna().shift(1).reset_index()
    )


def _autocorr_rolling(s: pd.Series, window: int, lag: int = 1) -> pd.Series:
    return s.rolling(window).apply(
        lambda x: pd.Series(x).autocorr(lag=lag), raw=False
    ).fillna(0).clip(-1, 1)


# ── BASE STRATEGY ────────────────────────────────────────────────────────────

class PPRFreqAI_v15_base(PPRFreqAI_1h_ATR_F05_NoLA):
    PATTERN_CODE = "ppr"   # override
    FSET_CODE = "rc"       # override

    # Отключаем нативную авто-генерацию FreqAI фич
    def feature_engineering_expand_all(self, dataframe, period, metadata, **kwargs):
        return dataframe

    def feature_engineering_expand_basic(self, dataframe, metadata, **kwargs):
        return dataframe

    # ── Главный метод: считает feature set + добавляет mark колонки ─────────

    def feature_engineering_standard(self, dataframe, metadata, **kwargs):
        if dataframe.empty:
            return dataframe

        # ATR нужен почти везде
        atr14 = ta.ATR(dataframe, timeperiod=14)
        dataframe["atr14"] = atr14

        # Считаем выбранный feature set
        if self.FSET_CODE == "rc":
            dataframe = self._compute_fset_rc(dataframe, atr14)
        elif self.FSET_CODE == "re":
            dataframe = self._compute_fset_re(dataframe, atr14)
        elif self.FSET_CODE == "ga":
            dataframe = self._compute_fset_ga(dataframe, atr14)
        elif self.FSET_CODE == "fp":
            dataframe = self._compute_fset_fp(dataframe, atr14)
        else:
            raise ValueError(f"Unknown FSET_CODE: {self.FSET_CODE}")

        # Mark колонки для XGB sample_weight (только нужные паттерны)
        # PATTERN_CODE='ml' → без mask, без sample_weight, чистый ML-only
        pat = self.PATTERN_CODE
        if pat in ("ppr", "pprpin", "pprob", "all"):
            dataframe["%-ppr_long_mark"] = _ppr_long(dataframe).astype(float)
            dataframe["%-ppr_short_mark"] = _ppr_short(dataframe).astype(float)
        if pat in ("pin", "pprpin", "all"):
            dataframe["%-pinbar_long_mark"] = _pinbar_long(dataframe).astype(float)
            dataframe["%-pinbar_short_mark"] = _pinbar_short(dataframe).astype(float)
        if pat in ("ob", "pprob", "all"):
            dataframe["%-ob_long_mark"] = _ob_long(dataframe).astype(float)
            dataframe["%-ob_short_mark"] = _ob_short(dataframe).astype(float)
        # pat == 'ml' → не добавляем mark, нет балансировки

        return dataframe

    # ── FEATURE SET RC: RAW COMPACT (8 фич) ─────────────────────────────────
    # STABLE_BOTH из multipair raw iter2 + LONG_ONLY/SHORT_ONLY
    def _compute_fset_rc(self, df: DataFrame, atr14: pd.Series) -> DataFrame:
        c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
        o = df["open"]

        # 1. atr_ratio_200 = ATR(14) / ATR(200)
        atr200 = ta.ATR(df, timeperiod=200)
        df["%-atr_ratio_200"] = (atr14 / (atr200 + EPS)).clip(0, 10)

        # 2. obv z-score 100
        obv = ta.OBV(df)
        df["%-obv_z100"] = (
            (obv - obv.rolling(100).mean()) / (obv.rolling(100).std() + EPS)
        ).clip(-5, 5)

        # 3-4. 1d_trend, 1d_atr_pct (с shift(1))
        d = _resample_d_shifted(df)
        if not d.empty:
            d_atr = ta.ATR(d, timeperiod=14)
            d["%-1d_atr_pct"] = (d_atr / (d["close"] + EPS)).clip(0, 0.15)
            d["%-1d_trend"] = (d["close"] > ta.EMA(d, timeperiod=20)).astype(float)
            df = pd.merge_asof(
                df.sort_values("date"),
                d[["date", "%-1d_atr_pct", "%-1d_trend"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
        df["%-1d_atr_pct"] = df.get("%-1d_atr_pct", 0.0).fillna(0)
        df["%-1d_trend"] = df.get("%-1d_trend", 0.0).fillna(0)

        # 5. autocorr_1_50
        lr = np.log(c / c.shift(1))
        df["%-autocorr_1_50"] = _autocorr_rolling(lr, 50, lag=1)

        # 6. dom_sin
        dom = pd.to_datetime(df["date"]).dt.day
        df["%-dom_sin"] = np.sin(2 * np.pi * dom / 31)

        # 7. dist_to_high_8
        df["%-dist_to_high_8"] = ((c - h.rolling(8).max()) / (atr14 + EPS)).clip(-10, 0)

        # 8. ema_dist_10
        df["%-ema_dist_10"] = ((c - ta.EMA(df, timeperiod=10)) / (c + EPS)).clip(-0.2, 0.2)

        return df

    # ── FEATURE SET RE: RAW EXTENDED (~28 фич) ──────────────────────────────
    # RC + WEAK_STABLE/NOISE с хорошим perm из multipair raw iter2 (без TRAP)
    def _compute_fset_re(self, df: DataFrame, atr14: pd.Series) -> DataFrame:
        # Базовый RC
        df = self._compute_fset_rc(df, atr14)
        c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
        o = df["open"]

        # Volume семейство (cmf, vol_ratio, obv_change)
        for n in [20, 50]:
            df[f"%-cmf_{n}"] = ((((c - l) - (h - c)) / (h - l + EPS)) * v).rolling(n).sum() / (v.rolling(n).sum() + EPS)
        df["%-vol_ratio_20"] = v / (v.rolling(20).mean() + EPS)
        obv = ta.OBV(df)
        df["%-obv_change_10"] = obv.diff(10) / (obv.rolling(50).std() + EPS)
        df["%-obv_change_50"] = obv.diff(50) / (obv.rolling(100).std() + EPS)

        # Momentum (cci)
        df["%-cci_14"] = ta.CCI(df, timeperiod=14)
        df["%-cci_21"] = ta.CCI(df, timeperiod=21)

        # MACD extended
        macd = ta.MACD(df)
        macd_hist_sign = np.sign(macd["macdhist"].fillna(0))
        zero_cross_sign = np.sign(macd["macd"].fillna(0))
        df["%-macd_z50"] = (
            (macd["macd"] - macd["macd"].rolling(50).mean())
            / (macd["macd"].rolling(50).std() + EPS)
        ).fillna(0).clip(-5, 5)
        # bars since hist flip / since macd zero cross
        for col, sign_series in [("bars_since_hist_flip", macd_hist_sign),
                                  ("bars_since_macd_zero_cross", zero_cross_sign)]:
            flip = (sign_series != sign_series.shift(1)).astype(int)
            bars = np.zeros(len(df))
            cnt = 0
            for i in range(len(df)):
                cnt = 0 if flip.iloc[i] else cnt + 1
                bars[i] = cnt
            df[f"%-{col}"] = np.minimum(bars, 100)

        # Ichimoku (tk_spread, cloud_thickness, chikou_dist)
        nine_p_h = df["high"].rolling(9).max()
        nine_p_l = df["low"].rolling(9).min()
        tenkan = (nine_p_h + nine_p_l) / 2
        twenty_six_h = df["high"].rolling(26).max()
        twenty_six_l = df["low"].rolling(26).min()
        kijun = (twenty_six_h + twenty_six_l) / 2
        df["%-tk_spread"] = (tenkan - kijun) / (atr14 + EPS)
        senkou_a = (tenkan + kijun) / 2
        fifty_two_h = df["high"].rolling(52).max()
        fifty_two_l = df["low"].rolling(52).min()
        senkou_b = (fifty_two_h + fifty_two_l) / 2
        df["%-cloud_thickness"] = (senkou_a - senkou_b) / (atr14 + EPS)
        df["%-chikou_dist"] = (c - c.shift(26)) / (atr14 + EPS)

        # Volatility extras
        df["%-bb_width_50"] = (
            (ta.BBANDS(df, timeperiod=50)["upperband"]
             - ta.BBANDS(df, timeperiod=50)["lowerband"])
            / (c + EPS)
        )
        for n in [10, 60]:
            lr_full = np.log(c / c.shift(1))
            df[f"%-realized_vol_{n}"] = lr_full.rolling(n).std() * np.sqrt(n)

        # Regime
        df["%-hurst_50"] = df["close"].rolling(50).apply(
            lambda x: np.log(np.max(x) - np.min(x) + EPS) / np.log(len(x)) if len(x) > 1 else 0,
            raw=True
        ).fillna(0.5)
        df["%-choppiness_14"] = (
            100 * np.log10(ta.ATR(df, timeperiod=14).rolling(14).sum() /
                           (df["high"].rolling(14).max() - df["low"].rolling(14).min() + EPS))
            / np.log10(14)
        ).fillna(50)
        df["%-vol_regime"] = (atr14 > atr14.rolling(100).mean()).astype(float)

        # Microstructure
        sign = np.where(c >= c.shift(1), 1, -1)
        cvd = pd.Series(sign * v.values, index=df.index).cumsum()
        df["%-cvd_change_20"] = (cvd - cvd.shift(20)) / (v.rolling(50).std() + EPS)

        # Returns extras
        lr = np.log(c / c.shift(1))
        df["%-logret_lag_8"] = lr.shift(8).fillna(0)
        df["%-cum_ret_5"] = (c / c.shift(5) - 1).fillna(0)
        df["%-autocorr_1_20"] = _autocorr_rolling(lr, 20, lag=1)

        # Time
        date = pd.to_datetime(df["date"])
        df["%-dow_sin"] = np.sin(2 * np.pi * date.dt.dayofweek / 7)
        hours_to_fri_8 = ((4 - date.dt.dayofweek) % 7) * 24 + (8 - date.dt.hour) % 24
        df["%-hours_to_friday_8utc"] = (hours_to_fri_8 / 168).clip(0, 1)

        # Sequence patterns / Trend extras
        inside = (
            (h < h.shift(1)) & (l > l.shift(1))
        ).astype(int)
        df["%-inside_bar_density_20"] = inside.rolling(20).mean()
        df["%-dmn_28"] = ta.MINUS_DI(df, timeperiod=28)
        df["%-ema_spread_50_200"] = (
            (ta.EMA(df, timeperiod=50) - ta.EMA(df, timeperiod=200)) / (c + EPS)
        )

        return df

    # ── FEATURE SET FP: FOCUSED-PLUS (14 фич) ──────────────────────────────
    # RC (8 фич) + 4 фичи из FI-открытий v15 (realized_vol_60, ema_spread_50_200,
    # hurst_50, dmn_28). Гипотеза: лучше для длинных горизонтов (h=24).
    def _compute_fset_fp(self, df: DataFrame, atr14: pd.Series) -> DataFrame:
        df = self._compute_fset_rc(df, atr14)  # 8 базовых RC фич
        c, h, l = df["close"], df["high"], df["low"]
        # realized vol 60h
        lr = np.log(c / c.shift(1))
        df["%-realized_vol_60"] = lr.rolling(60).std() * np.sqrt(60)
        # EMA spread 50/200 — trend strength
        df["%-ema_spread_50_200"] = (
            (ta.EMA(df, timeperiod=50) - ta.EMA(df, timeperiod=200)) / (c + EPS)
        )
        # Hurst proxy (rolling 50 log range)
        df["%-hurst_50"] = df["close"].rolling(50).apply(
            lambda x: np.log(np.max(x) - np.min(x) + EPS) / np.log(len(x)) if len(x) > 1 else 0,
            raw=True
        ).fillna(0.5)
        # DMN_28 — directional movement negative
        df["%-dmn_28"] = ta.MINUS_DI(df, timeperiod=28)
        return df

    # ── FEATURE SET GA: GROUP AGGREGATES (20 фич) ──────────────────────────
    # 4 группы × 5 агрегатов (mean/std/min/max/range) по строке
    def _compute_fset_ga(self, df: DataFrame, atr14: pd.Series) -> DataFrame:
        c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
        o = df["open"]
        date = pd.to_datetime(df["date"])

        # ── Группа 1: MOMENTUM (5 базовых индикаторов)
        mom = pd.DataFrame(index=df.index)
        for p in [7, 14, 28]:
            mom[f"rsi_{p}"] = ta.RSI(df, timeperiod=p)
        mom["cci_14"] = ta.CCI(df, timeperiod=14)
        mom["roc_5"] = ta.ROC(df, timeperiod=5)
        for agg in ["mean", "std", "min", "max"]:
            df[f"%-mom_agg_{agg}"] = mom.agg(agg, axis=1)
        df["%-mom_agg_range"] = df["%-mom_agg_max"] - df["%-mom_agg_min"]

        # ── Группа 2: VOLATILITY (5)
        vol = pd.DataFrame(index=df.index)
        for p in [7, 14, 28]:
            vol[f"atr_{p}"] = ta.ATR(df, timeperiod=p) / (c + EPS)
        vol["bb_width_20"] = (
            (ta.BBANDS(df, timeperiod=20)["upperband"]
             - ta.BBANDS(df, timeperiod=20)["lowerband"]) / (c + EPS)
        )
        lr = np.log(c / c.shift(1))
        vol["realized_vol_30"] = lr.rolling(30).std() * np.sqrt(30)
        for agg in ["mean", "std", "min", "max"]:
            df[f"%-vol_agg_{agg}"] = vol.agg(agg, axis=1)
        df["%-vol_agg_range"] = df["%-vol_agg_max"] - df["%-vol_agg_min"]

        # ── Группа 3: VOLUME (4-5)
        vlm = pd.DataFrame(index=df.index)
        obv = ta.OBV(df)
        vlm["obv_change_20"] = obv.diff(20) / (obv.rolling(50).std() + EPS)
        vlm["mfi_14"] = ta.MFI(df, timeperiod=14)
        vlm["cmf_20"] = (
            ((((c - l) - (h - c)) / (h - l + EPS)) * v).rolling(20).sum()
            / (v.rolling(20).sum() + EPS)
        )
        vlm["vol_ratio_20"] = v / (v.rolling(20).mean() + EPS)
        for agg in ["mean", "std", "min", "max"]:
            df[f"%-vlm_agg_{agg}"] = vlm.agg(agg, axis=1)
        df["%-vlm_agg_range"] = df["%-vlm_agg_max"] - df["%-vlm_agg_min"]

        # ── Группа 4: RETURNS (5)
        ret = pd.DataFrame(index=df.index)
        ret["logret_1"] = lr.fillna(0)
        ret["logret_5"] = np.log(c / c.shift(5)).fillna(0)
        ret["logret_20"] = np.log(c / c.shift(20)).fillna(0)
        ret["cum_ret_10"] = (c / c.shift(10) - 1).fillna(0)
        ret["autocorr_50"] = _autocorr_rolling(lr, 50, lag=1)
        for agg in ["mean", "std", "min", "max"]:
            df[f"%-ret_agg_{agg}"] = ret.agg(agg, axis=1)
        df["%-ret_agg_range"] = df["%-ret_agg_max"] - df["%-ret_agg_min"]

        return df

    # ── populate_entry_trend: pattern union mask + ML threshold ─────────────

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        thr_long = float(self.min_win_prob_long.value)
        thr_short = float(self.min_win_prob_short.value)
        if not all(c in dataframe.columns for c in ("&-tp_long", "&-tp_short", "do_predict")):
            return dataframe

        pat = self.PATTERN_CODE

        # PATTERN_CODE='ml' → чистый ML-only без mask
        if pat == "ml":
            dataframe.loc[
                (dataframe["&-tp_long"] > thr_long) & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                (dataframe["&-tp_short"] > thr_short) & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
            return dataframe

        # Собираем PPR/PinBar/OB маски в зависимости от PATTERN_CODE
        long_masks, short_masks = [], []
        if pat in ("ppr", "pprpin", "pprob", "all"):
            long_masks.append(_ppr_long(dataframe))
            short_masks.append(_ppr_short(dataframe))
        if pat in ("pin", "pprpin", "all"):
            long_masks.append(_pinbar_long(dataframe))
            short_masks.append(_pinbar_short(dataframe))
        if pat in ("ob", "pprob", "all"):
            long_masks.append(_ob_long(dataframe))
            short_masks.append(_ob_short(dataframe))

        if not long_masks or not short_masks:
            return dataframe

        long_mask = long_masks[0]
        for m in long_masks[1:]:
            long_mask = long_mask | m
        short_mask = short_masks[0]
        for m in short_masks[1:]:
            short_mask = short_mask | m

        dataframe.loc[
            long_mask & (dataframe["&-tp_long"] > thr_long) & (dataframe["do_predict"] == 1),
            "enter_long",
        ] = 1
        dataframe.loc[
            short_mask & (dataframe["&-tp_short"] > thr_short) & (dataframe["do_predict"] == 1),
            "enter_short",
        ] = 1
        return dataframe
