# Target Lab Report: ratchet_take_xrp_2h_rt_s15_l20_h6

**Pair:** XRP/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -0.768 | 1.5/2.5 | |
| default | Win Rate | 48.69% | 0.50/0.55 | |
| default | IC | 0.0434 | 0.02/0.04 | |
| default | Stability σ | 10.240 | 1.5/1.0 | |
| default | Tradability | 3228.48% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -0.768 vs 1.5/2.5 → ❌
- Win Rate: 0.487 vs 0.5/0.55 → ❌
- IC: 0.043 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 10.240 vs 1.5/1.0 → ❌
- Tradability: 32.285 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json