# Target Lab Report: ratchet_take_iota_2h_rr_tb3_s10_l05_h3

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -4.482 | 1.5/2.5 | |
| default | Win Rate | 45.96% | 0.50/0.55 | |
| default | IC | -0.0202 | 0.02/0.04 | |
| default | Stability σ | 9.770 | 1.5/1.0 | |
| default | Tradability | 3359.63% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -4.482 vs 1.5/2.5 → ❌
- Win Rate: 0.460 vs 0.5/0.55 → ❌
- IC: 0.020 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 9.770 vs 1.5/1.0 → ❌
- Tradability: 33.596 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json