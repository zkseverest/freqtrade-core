# Target Lab Report: ratchet_take_ltc_2h_rt_s10_l15_h6

**Pair:** LTC/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -0.869 | 1.5/2.5 | |
| default | Win Rate | 51.09% | 0.50/0.55 | |
| default | IC | 0.0086 | 0.02/0.04 | |
| default | Stability σ | 7.549 | 1.5/1.0 | |
| default | Tradability | 3198.64% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -0.869 vs 1.5/2.5 → ❌
- Win Rate: 0.511 vs 0.5/0.55 → ⚠️
- IC: 0.009 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 7.549 vs 1.5/1.0 → ❌
- Tradability: 31.986 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json