"""
PPRFreqAI_1h_ATR_v18 — Sharpe-trigger + НОВЫЕ группы фич (regime / deriv / volterm)
====================================================================================

Наследование: v18 → v17 → v16 → v15 → v9.
v18 = sharpe-only (из v17) + 3 новые группы признаков, прошедшие отсев
мультиколлинеарности (см. журнал v17, scripts/multicollinearity_v17.py).

Что добавляет v18:

1. ГРУППА `regime` (6 фич) — «тренд vs хаос» (forward Sharpe ≈ гладкость хода):
   r_adx_14, r_eff_ratio_24 (Kaufman ER), r_ret_autocorr_24, r_range_compress_48,
   r_btc_adx_14 (широкий рынок), r_rel_str_btc_24 (относит. сила к BTC).

2. ГРУППА `deriv` (3 фичи) — фьючерс-специфика (funding-экстремумы → сквизы):
   d_funding_mean_24, d_funding_z_72, d_mark_basis. Данные: feather funding_rate/mark.

3. ГРУППА `volterm` (3 фичи) — термоструктура волатильности:
   v_vol_ratio_24_168, v_ret_skew_50, v_atr_ratio_6_48.

4. ФЛАГ `use_ppr_gate` (freqai.use_ppr_gate, default true):
   true  → PPR-гейт входа (как v16/v17): вход только на PPR-барах.
   false → NO-GATE диагностика: вход на ЛЮБОМ баре где предсказанный Шарп > порога
           (проверка — даёт ли PPR edge или только режет частоту).

5. spw (ppr_sample_weight_multiplier) по умолчанию ВЫКЛ (1.0) — для forward_sharpe
   не мотивирован (FI идентичны с/без). Управляется конфигом (не кодом).

⚠️ LOOKAHEAD: все новые фичи past-only (rolling backward по закрытым 1h барам);
   funding/mark/BTC мёржатся merge_asof direction="backward" (только известное прошлое).

PCA — через конфиг: freqai.feature_parameters.principal_component_analysis = true.

Конфиг (ключи freqai):
   "feature_groups": ["baseline","levels","strategy_metrics","regime","deriv","volterm"],
   "use_ppr_gate": true,
   "ppr_sample_weight_multiplier": 1.0,
   "entry_params": {"min_sharpe_long": 0.6, "min_sharpe_short": 0.6}
"""

from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR_v17 import PPRFreqAI_1h_ATR_v17

# Каталог futures-данных в контейнере (как SPOT_DATA_DIR в v15)
FUT_DATA_DIR = "/freqtrade/user_data/data/binance/futures"
EPS = 1e-9


class PPRFreqAI_1h_ATR_v18(PPRFreqAI_1h_ATR_v17):
    """v18: sharpe-only + группы regime/deriv/volterm + флаг use_ppr_gate."""

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        _fr = self.config.get("freqai", {})
        # PPR-гейт входа. false → NO-GATE диагностика (вход по предсказанию на любом баре).
        self.use_ppr_gate: bool = bool(_fr.get("use_ppr_gate", True))

    # ── загрузка вспомогательных futures-данных (funding/mark/futures) ─────────
    @staticmethod
    def _load_fut_aux(pair: str, kind: str) -> pd.DataFrame:
        """Прямое чтение futures feather (kind ∈ funding_rate|mark|futures)."""
        sym = pair.replace("/", "_").replace(":", "_")  # BTC/USDT:USDT → BTC_USDT_USDT
        path = os.path.join(FUT_DATA_DIR, f"{sym}-1h-{kind}.feather")
        if not os.path.exists(path):
            return pd.DataFrame()
        try:
            df = pd.read_feather(path)
        except Exception:
            return pd.DataFrame()
        # freqtrade 2026.8 хранит ставку финансирования как ['date','funding_rate'], раньше это был
        # OHLCV со ставкой в колонке `open` (ошибка #45). Значения совпадают бит-в-бит (сверка
        # 2026-09-17). Без приведения имени `_merge_backward(..., "open", ...)` молча отдавал 0.0 и
        # признак d_funding_mean_24 становился константой (аудит bot1, bot21 с 14.09.2026).
        if kind == "funding_rate" and "funding_rate" in df.columns and "open" not in df.columns:
            df = df.rename(columns={"funding_rate": "open"})
        return df

    def _merge_backward(self, dataframe: DataFrame, aux: pd.DataFrame,
                        col_src: str, col_dst: str, default: float = 0.0) -> pd.Series:
        """merge_asof backward aux[col_src] → ряд, выровненный к dataframe (date-sorted)."""
        dataframe[col_dst] = default
        if aux.empty or col_src not in aux.columns or "date" not in aux.columns:
            return pd.Series(np.full(len(dataframe), default), index=dataframe.index)
        a = aux[["date", col_src]].copy()
        a["date"] = a["date"].astype(dataframe["date"].dtype)
        merged = pd.merge_asof(
            dataframe[["date"]].sort_values("date"),
            a.sort_values("date"), on="date", direction="backward",
        ).sort_values("date").reset_index(drop=True)
        return merged[col_src]

    # ── feature_engineering_standard: + regime / deriv / volterm ──────────────
    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        # baseline + levels/... (v15) + strategy_metrics (v16)
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)
        if dataframe.empty:
            return dataframe

        c, h, l = dataframe["close"], dataframe["high"], dataframe["low"]
        ret = c.pct_change()
        pair = metadata.get("pair", "")

        # ───── G_regime ─────
        if "regime" in self.feature_groups:
            dataframe["%-r_adx_14"] = (ta.ADX(dataframe, timeperiod=14) / 100.0).clip(0.0, 1.0).fillna(0.0)
            chg = (c - c.shift(24)).abs()
            volpath = c.diff().abs().rolling(24).sum()
            dataframe["%-r_eff_ratio_24"] = (chg / (volpath + EPS)).clip(0.0, 1.0).fillna(0.0)
            # lag-1 автокорреляция возвратов = rolling corr(ret, ret.shift(1)) (быстро, без .apply)
            dataframe["%-r_ret_autocorr_24"] = (
                ret.rolling(24).corr(ret.shift(1))
            ).clip(-1.0, 1.0).fillna(0.0)
            rng = (h - l)
            dataframe["%-r_range_compress_48"] = (
                rng / (rng.rolling(48).mean() + EPS)
            ).clip(0.0, 5.0).fillna(1.0)
            # BTC-фичи (широкий рынок + относит. сила). Для самого BTC rel_str ≈ 0.
            btc = self._load_fut_aux("BTC/USDT:USDT", "futures")
            if not btc.empty:
                btc_adx_full = ta.ADX(btc, timeperiod=14) / 100.0
                btc2 = pd.DataFrame({"date": btc["date"], "_badx": btc_adx_full.values,
                                     "_bret24": btc["close"].pct_change().rolling(24).sum().values})
                dataframe["%-r_btc_adx_14"] = self._merge_backward(
                    dataframe, btc2, "_badx", "_tmp_badx", 0.0).clip(0.0, 1.0).fillna(0.0).values
                bret24 = self._merge_backward(dataframe, btc2, "_bret24", "_tmp_bret", 0.0).values
                dataframe["%-r_rel_str_btc_24"] = (
                    ret.rolling(24).sum().values - bret24
                )
                dataframe["%-r_rel_str_btc_24"] = dataframe["%-r_rel_str_btc_24"].clip(-1.0, 1.0).fillna(0.0)
                dataframe.drop(columns=[x for x in ["_tmp_badx", "_tmp_bret"] if x in dataframe.columns],
                               inplace=True)
            else:
                dataframe["%-r_btc_adx_14"] = 0.0
                dataframe["%-r_rel_str_btc_24"] = 0.0

        # ───── G_deriv ─────
        if "deriv" in self.feature_groups:
            fund = self._load_fut_aux(pair, "funding_rate")
            fr = self._merge_backward(dataframe, fund, "open", "_tmp_fr", 0.0)
            dataframe["%-d_funding_mean_24"] = (
                fr.rolling(24).mean()
            ).clip(-0.01, 0.01).fillna(0.0).values
            dataframe["%-d_funding_z_72"] = (
                (fr - fr.rolling(72).mean()) / (fr.rolling(72).std() + EPS)
            ).clip(-5.0, 5.0).fillna(0.0).values
            mark = self._load_fut_aux(pair, "mark")
            mk = self._merge_backward(dataframe, mark, "close", "_tmp_mk", float("nan"))
            basis = ((c.values - mk.values) / (mk.values + EPS))
            dataframe["%-d_mark_basis"] = pd.Series(basis, index=dataframe.index).clip(-0.05, 0.05).fillna(0.0)
            dataframe.drop(columns=[x for x in ["_tmp_fr", "_tmp_mk"] if x in dataframe.columns],
                           inplace=True)

        # ───── G_volterm ─────
        if "volterm" in self.feature_groups:
            dataframe["%-v_vol_ratio_24_168"] = (
                ret.rolling(24).std() / (ret.rolling(168, min_periods=60).std() + EPS)
            ).clip(0.0, 5.0).fillna(1.0)
            dataframe["%-v_ret_skew_50"] = (
                ret.rolling(50, min_periods=20).skew()
            ).clip(-3.0, 3.0).fillna(0.0)
            atr6 = ta.ATR(dataframe, timeperiod=6)
            atr48 = ta.ATR(dataframe, timeperiod=48)
            dataframe["%-v_atr_ratio_6_48"] = (
                atr6 / (atr48 + EPS)
            ).clip(0.0, 5.0).fillna(1.0)

        return dataframe

    # ── populate_entry_trend: флаг use_ppr_gate ───────────────────────────────
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if self.use_ppr_gate:
            return super().populate_entry_trend(dataframe, metadata)

        # NO-GATE: вход по предсказанию Шарпа на ЛЮБОМ баре (диагностика ценности PPR-гейта)
        t_sharpe = "&-fwd_sharpe"
        if t_sharpe not in dataframe.columns or "do_predict" not in dataframe.columns:
            return dataframe
        base = dataframe["do_predict"] == 1
        dataframe.loc[base & (dataframe[t_sharpe] > self.min_sharpe_long), "enter_long"] = 1
        dataframe.loc[base & (dataframe[t_sharpe] < -self.min_sharpe_short), "enter_short"] = 1
        return dataframe
