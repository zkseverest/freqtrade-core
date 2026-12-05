# Target Lab Report: ratchet_take_xrp_2h_rt_s10_l20_h6

**Pair:** XRP/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -0.503 | 1.5/2.5 | |
| default | Win Rate | 48.77% | 0.50/0.55 | |
| default | IC | 0.0452 | 0.02/0.04 | |
| default | Stability σ | 9.991 | 1.5/1.0 | |
| default | Tradability | 3057.93% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -0.503 vs 1.5/2.5 → ❌
- Win Rate: 0.488 vs 0.5/0.55 → ❌
- IC: 0.045 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 9.991 vs 1.5/1.0 → ❌
- Tradability: 30.579 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json