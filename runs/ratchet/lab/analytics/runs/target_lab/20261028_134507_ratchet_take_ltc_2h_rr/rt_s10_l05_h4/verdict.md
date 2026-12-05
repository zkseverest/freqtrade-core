# Target Lab Report: ratchet_take_ltc_2h_rr_rt_s10_l05_h4

**Pair:** LTC/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -2.741 | 1.5/2.5 | |
| default | Win Rate | 48.61% | 0.50/0.55 | |
| default | IC | -0.0215 | 0.02/0.04 | |
| default | Stability σ | 5.494 | 1.5/1.0 | |
| default | Tradability | 2554.95% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -2.741 vs 1.5/2.5 → ❌
- Win Rate: 0.486 vs 0.5/0.55 → ❌
- IC: 0.022 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 5.494 vs 1.5/1.0 → ❌
- Tradability: 25.549 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json