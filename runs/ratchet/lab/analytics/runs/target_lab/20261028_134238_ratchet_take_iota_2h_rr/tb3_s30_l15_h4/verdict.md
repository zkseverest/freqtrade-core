# Target Lab Report: ratchet_take_iota_2h_rr_tb3_s30_l15_h4

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -0.951 | 1.5/2.5 | |
| default | Win Rate | 50.46% | 0.50/0.55 | |
| default | IC | 0.0033 | 0.02/0.04 | |
| default | Stability σ | 8.875 | 1.5/1.0 | |
| default | Tradability | 0.00% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -0.951 vs 1.5/2.5 → ❌
- Win Rate: 0.505 vs 0.5/0.55 → ⚠️
- IC: 0.003 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 8.875 vs 1.5/1.0 → ❌
- Tradability: 0.000 vs 0.25/0.4 → ❌

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json