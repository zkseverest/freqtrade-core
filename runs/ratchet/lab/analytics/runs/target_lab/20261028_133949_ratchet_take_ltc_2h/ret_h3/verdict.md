# Target Lab Report: ratchet_take_ltc_2h_ret_h3

**Pair:** LTC/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -0.888 | 1.5/2.5 | |
| default | Win Rate | 52.59% | 0.50/0.55 | |
| default | IC | -0.0324 | 0.02/0.04 | |
| default | Stability σ | 7.565 | 1.5/1.0 | |
| default | Tradability | 3102.99% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -0.888 vs 1.5/2.5 → ❌
- Win Rate: 0.526 vs 0.5/0.55 → ⚠️
- IC: 0.032 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 7.565 vs 1.5/1.0 → ❌
- Tradability: 31.030 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json