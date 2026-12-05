# Target Lab Report: ratchet_take_band_2h_top_m12

**Pair:** BAND/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -2.564 | 1.5/2.5 | |
| default | Win Rate | 47.96% | 0.50/0.55 | |
| default | IC | -0.0820 | 0.02/0.04 | |
| default | Stability σ | 8.755 | 1.5/1.0 | |
| default | Tradability | 1223.00% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -2.564 vs 1.5/2.5 → ❌
- Win Rate: 0.480 vs 0.5/0.55 → ❌
- IC: 0.082 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 8.755 vs 1.5/1.0 → ❌
- Tradability: 12.230 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json