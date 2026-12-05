# Target Lab Report: ratchet_take_dash_2h_mfx_h4

**Pair:** DASH/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -1.089 | 1.5/2.5 | |
| default | Win Rate | 48.54% | 0.50/0.55 | |
| default | IC | 0.0508 | 0.02/0.04 | |
| default | Stability σ | 7.443 | 1.5/1.0 | |
| default | Tradability | 3526.84% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -1.089 vs 1.5/2.5 → ❌
- Win Rate: 0.485 vs 0.5/0.55 → ❌
- IC: 0.051 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 7.443 vs 1.5/1.0 → ❌
- Tradability: 35.268 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json