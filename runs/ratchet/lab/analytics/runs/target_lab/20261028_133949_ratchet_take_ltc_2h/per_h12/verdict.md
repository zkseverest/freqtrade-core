# Target Lab Report: ratchet_take_ltc_2h_per_h12

**Pair:** LTC/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -0.363 | 1.5/2.5 | |
| default | Win Rate | 50.55% | 0.50/0.55 | |
| default | IC | -0.0568 | 0.02/0.04 | |
| default | Stability σ | 8.564 | 1.5/1.0 | |
| default | Tradability | 1958.40% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -0.363 vs 1.5/2.5 → ❌
- Win Rate: 0.506 vs 0.5/0.55 → ⚠️
- IC: 0.057 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 8.564 vs 1.5/1.0 → ❌
- Tradability: 19.584 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json