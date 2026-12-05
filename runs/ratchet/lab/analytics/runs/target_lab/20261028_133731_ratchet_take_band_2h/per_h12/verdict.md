# Target Lab Report: ratchet_take_band_2h_per_h12

**Pair:** BAND/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -0.898 | 1.5/2.5 | |
| default | Win Rate | 48.65% | 0.50/0.55 | |
| default | IC | -0.0603 | 0.02/0.04 | |
| default | Stability σ | 8.222 | 1.5/1.0 | |
| default | Tradability | 1181.57% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -0.898 vs 1.5/2.5 → ❌
- Win Rate: 0.486 vs 0.5/0.55 → ❌
- IC: 0.060 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 8.222 vs 1.5/1.0 → ❌
- Tradability: 11.816 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json