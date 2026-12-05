# Target Lab Report: ratchet_take_iota_2h_rt_s05_l10_h3

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -3.945 | 1.5/2.5 | |
| default | Win Rate | 46.82% | 0.50/0.55 | |
| default | IC | -0.0061 | 0.02/0.04 | |
| default | Stability σ | 12.268 | 1.5/1.0 | |
| default | Tradability | 2335.29% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -3.945 vs 1.5/2.5 → ❌
- Win Rate: 0.468 vs 0.5/0.55 → ❌
- IC: 0.006 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 12.268 vs 1.5/1.0 → ❌
- Tradability: 23.353 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json