# Target Lab Report: ratchet_take_iota_2h_top_m6

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -2.235 | 1.5/2.5 | |
| default | Win Rate | 47.01% | 0.50/0.55 | |
| default | IC | -0.0520 | 0.02/0.04 | |
| default | Stability σ | 12.538 | 1.5/1.0 | |
| default | Tradability | 1828.09% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -2.235 vs 1.5/2.5 → ❌
- Win Rate: 0.470 vs 0.5/0.55 → ❌
- IC: 0.052 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 12.538 vs 1.5/1.0 → ❌
- Tradability: 18.281 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json