# Target Lab Report: ratchet_take_xrp_2h_mae_h4

**Pair:** XRP/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -4.150 | 1.5/2.5 | |
| default | Win Rate | 47.82% | 0.50/0.55 | |
| default | IC | 0.0715 | 0.02/0.04 | |
| default | Stability σ | 2.276 | 1.5/1.0 | |
| default | Tradability | 4121.49% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -4.150 vs 1.5/2.5 → ❌
- Win Rate: 0.478 vs 0.5/0.55 → ❌
- IC: 0.072 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 2.276 vs 1.5/1.0 → ❌
- Tradability: 41.215 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json