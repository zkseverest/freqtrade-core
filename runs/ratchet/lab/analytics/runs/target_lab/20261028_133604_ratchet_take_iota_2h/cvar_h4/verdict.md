# Target Lab Report: ratchet_take_iota_2h_cvar_h4

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -2.884 | 1.5/2.5 | |
| default | Win Rate | 47.48% | 0.50/0.55 | |
| default | IC | -0.0327 | 0.02/0.04 | |
| default | Stability σ | 6.737 | 1.5/1.0 | |
| default | Tradability | 1366.83% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -2.884 vs 1.5/2.5 → ❌
- Win Rate: 0.475 vs 0.5/0.55 → ❌
- IC: 0.033 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 6.737 vs 1.5/1.0 → ❌
- Tradability: 13.668 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json