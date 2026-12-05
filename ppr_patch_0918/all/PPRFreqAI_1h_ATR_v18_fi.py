"""
PPRFreqAI_1h_ATR_v18_fi — v18_deriv с РЕДУКЦИЕЙ признаков по FI-whitelist
=========================================================================

Наследование: v18_fi → v18 → ... → v9.
Только сокращение набора фич (для теста «фичи vs профит/время обучения»).

Механика: feature_engineering_standard — последний хук, выполняется для КАЖДОЙ
пары (own + corr из include_corr_pairlist), и к этому моменту в dataframe уже есть
ВСЕ фичи (expand_basic + standard + группы) с ЧИСТЫМИ именами (до переименования
FreqAI в _gen_<pair>). Поэтому drop тут управляет и own, и corr фичами:
  - own clean (sm_*, d_*, dist_week_*, pivot_*, 1d_atr_pct, ...) — дропаются по имени
  - expand (rsi_14/atr_pct_14/roc_12/ema20_dist/ema50_slope) — дроп тут → исчезают
    и у own, и у ВСЕХ corr-пар (FreqAI генерит их per-pair тем же хуком)

keep-list — базовые имена (без %-), из freqai.feature_keep. Пусто → ничего не режем.

Конфиг (freqai):
  "feature_keep": ["1d_atr_pct","sm_ret_kurt_168", ... , "ema50_slope","atr_pct_14"]
"""

from __future__ import annotations

from pandas import DataFrame

from PPRFreqAI_1h_ATR_v18 import PPRFreqAI_1h_ATR_v18


class PPRFreqAI_1h_ATR_v18_fi(PPRFreqAI_1h_ATR_v18):
    """v18_fi: v18_deriv + whitelist-редукция признаков (freqai.feature_keep)."""

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)
        if dataframe.empty:
            return dataframe
        keep = set(self.config.get("freqai", {}).get("feature_keep", []))
        if keep:
            drop = [c for c in dataframe.columns if c.startswith("%-") and c[2:] not in keep]
            if drop:
                dataframe.drop(columns=drop, inplace=True)
        return dataframe
