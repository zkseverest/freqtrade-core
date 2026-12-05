# Target Lab Report: ratchet_take_iota_2h_dst_h3

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -1.120 | 1.5/2.5 | |
| default | Win Rate | 48.51% | 0.50/0.55 | |
| default | IC | 0.8196 | 0.02/0.04 | |
| default | Stability σ | 6.167 | 1.5/1.0 | |
| default | Tradability | 6791.45% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -1.120 vs 1.5/2.5 → ❌
- Win Rate: 0.485 vs 0.5/0.55 → ❌
- IC: 0.820 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 6.167 vs 1.5/1.0 → ❌
- Tradability: 67.914 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json