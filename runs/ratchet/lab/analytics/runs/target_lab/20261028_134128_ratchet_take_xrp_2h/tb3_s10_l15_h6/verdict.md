# Target Lab Report: ratchet_take_xrp_2h_tb3_s10_l15_h6

**Pair:** XRP/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -0.007 | 1.5/2.5 | |
| default | Win Rate | 48.98% | 0.50/0.55 | |
| default | IC | 0.0528 | 0.02/0.04 | |
| default | Stability σ | 9.531 | 1.5/1.0 | |
| default | Tradability | 2048.65% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -0.007 vs 1.5/2.5 → ❌
- Win Rate: 0.490 vs 0.5/0.55 → ❌
- IC: 0.053 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 9.531 vs 1.5/1.0 → ❌
- Tradability: 20.486 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json