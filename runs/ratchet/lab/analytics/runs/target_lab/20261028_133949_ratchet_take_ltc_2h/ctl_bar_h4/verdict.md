# Target Lab Report: ratchet_take_ltc_2h_ctl_bar_h4

**Pair:** LTC/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -1.445 | 1.5/2.5 | |
| default | Win Rate | 49.06% | 0.50/0.55 | |
| default | IC | 0.0426 | 0.02/0.04 | |
| default | Stability σ | 7.741 | 1.5/1.0 | |
| default | Tradability | 0.00% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -1.445 vs 1.5/2.5 → ❌
- Win Rate: 0.491 vs 0.5/0.55 → ❌
- IC: 0.043 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 7.741 vs 1.5/1.0 → ❌
- Tradability: 0.000 vs 0.25/0.4 → ❌

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json