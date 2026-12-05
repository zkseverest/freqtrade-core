# Target Lab Report: ratchet_take_ltc_2h_rt_s15_l20_h4

**Pair:** LTC/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -0.681 | 1.5/2.5 | |
| default | Win Rate | 52.05% | 0.50/0.55 | |
| default | IC | -0.0103 | 0.02/0.04 | |
| default | Stability σ | 7.870 | 1.5/1.0 | |
| default | Tradability | 3295.43% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -0.681 vs 1.5/2.5 → ❌
- Win Rate: 0.521 vs 0.5/0.55 → ⚠️
- IC: 0.010 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 7.870 vs 1.5/1.0 → ❌
- Tradability: 32.954 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json