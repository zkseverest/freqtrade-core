# Target Lab Report: ratchet_take_band_2h_dst_h6

**Pair:** BAND/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -3.396 | 1.5/2.5 | |
| default | Win Rate | 48.71% | 0.50/0.55 | |
| default | IC | 0.4156 | 0.02/0.04 | |
| default | Stability σ | 5.459 | 1.5/1.0 | |
| default | Tradability | 2250.72% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -3.396 vs 1.5/2.5 → ❌
- Win Rate: 0.487 vs 0.5/0.55 → ❌
- IC: 0.416 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 5.459 vs 1.5/1.0 → ❌
- Tradability: 22.507 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json