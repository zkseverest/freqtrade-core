# Target Lab Report: ratchet_take_band_2h_mfx_h3

**Pair:** BAND/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -2.812 | 1.5/2.5 | |
| default | Win Rate | 48.57% | 0.50/0.55 | |
| default | IC | 0.0439 | 0.02/0.04 | |
| default | Stability σ | 4.687 | 1.5/1.0 | |
| default | Tradability | 3004.04% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -2.812 vs 1.5/2.5 → ❌
- Win Rate: 0.486 vs 0.5/0.55 → ❌
- IC: 0.044 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 4.687 vs 1.5/1.0 → ❌
- Tradability: 30.040 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json