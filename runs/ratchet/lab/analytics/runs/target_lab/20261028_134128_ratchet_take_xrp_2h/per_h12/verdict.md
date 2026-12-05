# Target Lab Report: ratchet_take_xrp_2h_per_h12

**Pair:** XRP/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | 2.608 | 1.5/2.5 | |
| default | Win Rate | 47.85% | 0.50/0.55 | |
| default | IC | -0.1016 | 0.02/0.04 | |
| default | Stability σ | 9.497 | 1.5/1.0 | |
| default | Tradability | 1823.32% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: 2.608 vs 1.5/2.5 → ✅
- Win Rate: 0.479 vs 0.5/0.55 → ❌
- IC: 0.102 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 9.497 vs 1.5/1.0 → ❌
- Tradability: 18.233 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json