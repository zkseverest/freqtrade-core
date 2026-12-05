# Target Lab Report: ratchet_take_band_2h_rt_s10_l15_h6

**Pair:** BAND/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -4.919 | 1.5/2.5 | |
| default | Win Rate | 48.19% | 0.50/0.55 | |
| default | IC | 0.0132 | 0.02/0.04 | |
| default | Stability σ | 5.256 | 1.5/1.0 | |
| default | Tradability | 2360.48% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -4.919 vs 1.5/2.5 → ❌
- Win Rate: 0.482 vs 0.5/0.55 → ❌
- IC: 0.013 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 5.256 vs 1.5/1.0 → ❌
- Tradability: 23.605 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json