# Target Lab Report: ratchet_take_ltc_2h_eff_h3

**Pair:** LTC/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -2.156 | 1.5/2.5 | |
| default | Win Rate | 50.92% | 0.50/0.55 | |
| default | IC | -0.0486 | 0.02/0.04 | |
| default | Stability σ | 8.087 | 1.5/1.0 | |
| default | Tradability | 2471.39% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -2.156 vs 1.5/2.5 → ❌
- Win Rate: 0.509 vs 0.5/0.55 → ⚠️
- IC: 0.049 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 8.087 vs 1.5/1.0 → ❌
- Tradability: 24.714 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json