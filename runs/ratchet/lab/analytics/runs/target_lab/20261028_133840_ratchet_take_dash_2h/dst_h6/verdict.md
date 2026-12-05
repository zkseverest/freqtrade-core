# Target Lab Report: ratchet_take_dash_2h_dst_h6

**Pair:** DASH/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -0.154 | 1.5/2.5 | |
| default | Win Rate | 49.38% | 0.50/0.55 | |
| default | IC | 0.5073 | 0.02/0.04 | |
| default | Stability σ | 7.100 | 1.5/1.0 | |
| default | Tradability | 3054.56% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -0.154 vs 1.5/2.5 → ❌
- Win Rate: 0.494 vs 0.5/0.55 → ❌
- IC: 0.507 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 7.100 vs 1.5/1.0 → ❌
- Tradability: 30.546 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json