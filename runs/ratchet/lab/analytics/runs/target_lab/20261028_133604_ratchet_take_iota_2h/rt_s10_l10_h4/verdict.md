# Target Lab Report: ratchet_take_iota_2h_rt_s10_l10_h4

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -4.366 | 1.5/2.5 | |
| default | Win Rate | 46.55% | 0.50/0.55 | |
| default | IC | 0.0033 | 0.02/0.04 | |
| default | Stability σ | 12.750 | 1.5/1.0 | |
| default | Tradability | 2734.55% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -4.366 vs 1.5/2.5 → ❌
- Win Rate: 0.465 vs 0.5/0.55 → ❌
- IC: 0.003 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 12.750 vs 1.5/1.0 → ❌
- Tradability: 27.345 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json