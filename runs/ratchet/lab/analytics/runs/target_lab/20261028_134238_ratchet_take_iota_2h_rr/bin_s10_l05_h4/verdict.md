# Target Lab Report: ratchet_take_iota_2h_rr_bin_s10_l05_h4

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -2.609 | 1.5/2.5 | |
| default | Win Rate | 45.55% | 0.50/0.55 | |
| default | IC | 0.0115 | 0.02/0.04 | |
| default | Stability σ | 10.476 | 1.5/1.0 | |
| default | Tradability | 0.00% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -2.609 vs 1.5/2.5 → ❌
- Win Rate: 0.455 vs 0.5/0.55 → ❌
- IC: 0.011 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 10.476 vs 1.5/1.0 → ❌
- Tradability: 0.000 vs 0.25/0.4 → ❌

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json