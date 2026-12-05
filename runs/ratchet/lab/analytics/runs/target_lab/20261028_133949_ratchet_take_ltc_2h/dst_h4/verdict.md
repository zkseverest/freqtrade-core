# Target Lab Report: ratchet_take_ltc_2h_dst_h4

**Pair:** LTC/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **REWORK**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | 0.322 | 1.5/2.5 | |
| default | Win Rate | 51.30% | 0.50/0.55 | |
| default | IC | 0.6333 | 0.02/0.04 | |
| default | Stability σ | 5.439 | 1.5/1.0 | |
| default | Tradability | 4782.00% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: 0.322 vs 1.5/2.5 → ❌
- Win Rate: 0.513 vs 0.5/0.55 → ⚠️
- IC: 0.633 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 5.439 vs 1.5/1.0 → ❌
- Tradability: 47.820 vs 0.25/0.4 → ✅

## Next Steps
- Изменить горизонт (±50%)
- Нормализовать таргет на ATR или волатильность
- Рассмотреть переход к классификации (triple-barrier)

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json