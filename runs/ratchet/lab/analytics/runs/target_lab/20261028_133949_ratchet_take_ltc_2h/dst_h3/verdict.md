# Target Lab Report: ratchet_take_ltc_2h_dst_h3

**Pair:** LTC/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -0.334 | 1.5/2.5 | |
| default | Win Rate | 50.50% | 0.50/0.55 | |
| default | IC | 0.6976 | 0.02/0.04 | |
| default | Stability σ | 4.579 | 1.5/1.0 | |
| default | Tradability | 5537.89% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -0.334 vs 1.5/2.5 → ❌
- Win Rate: 0.505 vs 0.5/0.55 → ⚠️
- IC: 0.698 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 4.579 vs 1.5/1.0 → ❌
- Tradability: 55.379 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json