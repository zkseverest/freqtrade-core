# Target Lab Report: ratchet_take_xrp_2h_mfx_h3

**Pair:** XRP/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | 0.146 | 1.5/2.5 | |
| default | Win Rate | 47.68% | 0.50/0.55 | |
| default | IC | 0.0742 | 0.02/0.04 | |
| default | Stability σ | 7.708 | 1.5/1.0 | |
| default | Tradability | 4087.56% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: 0.146 vs 1.5/2.5 → ❌
- Win Rate: 0.477 vs 0.5/0.55 → ❌
- IC: 0.074 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 7.708 vs 1.5/1.0 → ❌
- Tradability: 40.876 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json