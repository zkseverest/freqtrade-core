# Target Lab Report: ratchet_take_xrp_2h_eff_h4

**Pair:** XRP/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -1.509 | 1.5/2.5 | |
| default | Win Rate | 48.38% | 0.50/0.55 | |
| default | IC | -0.0527 | 0.02/0.04 | |
| default | Stability σ | 10.052 | 1.5/1.0 | |
| default | Tradability | 1783.79% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -1.509 vs 1.5/2.5 → ❌
- Win Rate: 0.484 vs 0.5/0.55 → ❌
- IC: 0.053 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 10.052 vs 1.5/1.0 → ❌
- Tradability: 17.838 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json