# Target Lab Report: ratchet_take_iota_2h_rt_s10_l20_h3

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -3.755 | 1.5/2.5 | |
| default | Win Rate | 46.77% | 0.50/0.55 | |
| default | IC | 0.0038 | 0.02/0.04 | |
| default | Stability σ | 13.683 | 1.5/1.0 | |
| default | Tradability | 2735.51% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -3.755 vs 1.5/2.5 → ❌
- Win Rate: 0.468 vs 0.5/0.55 → ❌
- IC: 0.004 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 13.683 vs 1.5/1.0 → ❌
- Tradability: 27.355 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json