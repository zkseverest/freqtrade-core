# Target Lab Report: ratchet_take_band_2h_top_m6

**Pair:** BAND/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -3.081 | 1.5/2.5 | |
| default | Win Rate | 48.11% | 0.50/0.55 | |
| default | IC | -0.0668 | 0.02/0.04 | |
| default | Stability σ | 7.186 | 1.5/1.0 | |
| default | Tradability | 1646.67% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -3.081 vs 1.5/2.5 → ❌
- Win Rate: 0.481 vs 0.5/0.55 → ❌
- IC: 0.067 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 7.186 vs 1.5/1.0 → ❌
- Tradability: 16.467 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json