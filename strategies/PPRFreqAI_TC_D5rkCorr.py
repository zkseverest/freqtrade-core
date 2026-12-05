"""
PPRFreqAI_TC_D5rkCorr — D5rk (28ф) + 6 cross-market corr-фич (прямое чтение BTC/ETH/SOL feather).
Тест гипотезы §14: даёт ли рыночный контекст (волатильность+тренд BTC/ETH/SOL) набору D5rk
тайминг крупных движений как у F0 (F0 имеет 6 corr-фич, D5rk — нет; деньги 35 vs −1 при IC≈).
include_corr_pairlist=[] (corr через _add_cross_market, НЕ FreqAI-механизм). identifier=tcm_d5rkcorr.
"""
from PPRFreqAI_TC_D5rk import PPRFreqAI_TC_D5rk


class PPRFreqAI_TC_D5rkCorr(PPRFreqAI_TC_D5rk):
    # 6 cross-market фич: atr_pct_14 + ema50_slope для каждой пары (эмит в _add_cross_market).
    _CORR_PAIRS = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]
