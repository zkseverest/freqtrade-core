# Target Lab Report: ratchet_take_band_2h_rr_rt_s30_l15_h4

**Pair:** BAND/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -3.790 | 1.5/2.5 | |
| default | Win Rate | 49.25% | 0.50/0.55 | |
| default | IC | -0.0116 | 0.02/0.04 | |
| default | Stability σ | 5.660 | 1.5/1.0 | |
| default | Tradability | 2434.80% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -3.790 vs 1.5/2.5 → ❌
- Win Rate: 0.493 vs 0.5/0.55 → ❌
- IC: 0.012 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 5.660 vs 1.5/1.0 → ❌
- Tradability: 24.348 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json