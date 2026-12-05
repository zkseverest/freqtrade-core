# Target Lab Report: ratchet_take_dash_2h_dst_h3

**Pair:** DASH/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -0.465 | 1.5/2.5 | |
| default | Win Rate | 49.32% | 0.50/0.55 | |
| default | IC | 0.6709 | 0.02/0.04 | |
| default | Stability σ | 5.243 | 1.5/1.0 | |
| default | Tradability | 4339.71% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -0.465 vs 1.5/2.5 → ❌
- Win Rate: 0.493 vs 0.5/0.55 → ❌
- IC: 0.671 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 5.243 vs 1.5/1.0 → ❌
- Tradability: 43.397 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json