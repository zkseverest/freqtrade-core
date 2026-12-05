# Target Lab Report: ratchet_take_xrp_2h_rt_s15_l20_h3

**Pair:** XRP/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -1.298 | 1.5/2.5 | |
| default | Win Rate | 49.06% | 0.50/0.55 | |
| default | IC | -0.0017 | 0.02/0.04 | |
| default | Stability σ | 8.989 | 1.5/1.0 | |
| default | Tradability | 3190.89% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -1.298 vs 1.5/2.5 → ❌
- Win Rate: 0.491 vs 0.5/0.55 → ❌
- IC: 0.002 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 8.989 vs 1.5/1.0 → ❌
- Tradability: 31.909 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json