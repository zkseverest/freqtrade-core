# Target Lab Report: ratchet_take_iota_2h_rr_rt_s30_l15_h3

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -3.601 | 1.5/2.5 | |
| default | Win Rate | 47.00% | 0.50/0.55 | |
| default | IC | -0.0244 | 0.02/0.04 | |
| default | Stability σ | 13.669 | 1.5/1.0 | |
| default | Tradability | 2703.63% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -3.601 vs 1.5/2.5 → ❌
- Win Rate: 0.470 vs 0.5/0.55 → ❌
- IC: 0.024 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 13.669 vs 1.5/1.0 → ❌
- Tradability: 27.036 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json