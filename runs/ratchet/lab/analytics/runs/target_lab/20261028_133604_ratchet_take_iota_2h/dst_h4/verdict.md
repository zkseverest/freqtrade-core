# Target Lab Report: ratchet_take_iota_2h_dst_h4

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -0.907 | 1.5/2.5 | |
| default | Win Rate | 48.27% | 0.50/0.55 | |
| default | IC | 0.7757 | 0.02/0.04 | |
| default | Stability σ | 7.031 | 1.5/1.0 | |
| default | Tradability | 5840.88% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -0.907 vs 1.5/2.5 → ❌
- Win Rate: 0.483 vs 0.5/0.55 → ❌
- IC: 0.776 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 7.031 vs 1.5/1.0 → ❌
- Tradability: 58.409 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json