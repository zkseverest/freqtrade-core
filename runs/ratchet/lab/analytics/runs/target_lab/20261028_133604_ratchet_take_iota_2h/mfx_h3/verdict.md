# Target Lab Report: ratchet_take_iota_2h_mfx_h3

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -2.462 | 1.5/2.5 | |
| default | Win Rate | 47.13% | 0.50/0.55 | |
| default | IC | 0.0443 | 0.02/0.04 | |
| default | Stability σ | 10.517 | 1.5/1.0 | |
| default | Tradability | 3398.15% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -2.462 vs 1.5/2.5 → ❌
- Win Rate: 0.471 vs 0.5/0.55 → ❌
- IC: 0.044 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 10.517 vs 1.5/1.0 → ❌
- Tradability: 33.982 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json