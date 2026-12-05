# Target Lab Report: ratchet_take_ltc_2h_mfx_h3

**Pair:** LTC/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -1.638 | 1.5/2.5 | |
| default | Win Rate | 49.60% | 0.50/0.55 | |
| default | IC | 0.0419 | 0.02/0.04 | |
| default | Stability σ | 6.310 | 1.5/1.0 | |
| default | Tradability | 4063.07% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -1.638 vs 1.5/2.5 → ❌
- Win Rate: 0.496 vs 0.5/0.55 → ❌
- IC: 0.042 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 6.310 vs 1.5/1.0 → ❌
- Tradability: 40.631 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json