# Target Lab Report: ratchet_take_iota_2h_top_m12

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -1.788 | 1.5/2.5 | |
| default | Win Rate | 47.02% | 0.50/0.55 | |
| default | IC | -0.0602 | 0.02/0.04 | |
| default | Stability σ | 14.740 | 1.5/1.0 | |
| default | Tradability | 1330.73% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -1.788 vs 1.5/2.5 → ❌
- Win Rate: 0.470 vs 0.5/0.55 → ❌
- IC: 0.060 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 14.740 vs 1.5/1.0 → ❌
- Tradability: 13.307 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json