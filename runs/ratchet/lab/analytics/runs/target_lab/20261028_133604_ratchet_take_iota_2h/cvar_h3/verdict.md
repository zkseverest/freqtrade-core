# Target Lab Report: ratchet_take_iota_2h_cvar_h3

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -3.271 | 1.5/2.5 | |
| default | Win Rate | 47.05% | 0.50/0.55 | |
| default | IC | -0.0441 | 0.02/0.04 | |
| default | Stability σ | 10.552 | 1.5/1.0 | |
| default | Tradability | 1159.83% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -3.271 vs 1.5/2.5 → ❌
- Win Rate: 0.470 vs 0.5/0.55 → ❌
- IC: 0.044 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 10.552 vs 1.5/1.0 → ❌
- Tradability: 11.598 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json