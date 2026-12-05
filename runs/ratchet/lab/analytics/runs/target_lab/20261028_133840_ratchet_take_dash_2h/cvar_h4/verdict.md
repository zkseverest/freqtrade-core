# Target Lab Report: ratchet_take_dash_2h_cvar_h4

**Pair:** DASH/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -2.406 | 1.5/2.5 | |
| default | Win Rate | 47.82% | 0.50/0.55 | |
| default | IC | -0.0307 | 0.02/0.04 | |
| default | Stability σ | 4.394 | 1.5/1.0 | |
| default | Tradability | 1399.89% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -2.406 vs 1.5/2.5 → ❌
- Win Rate: 0.478 vs 0.5/0.55 → ❌
- IC: 0.031 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 4.394 vs 1.5/1.0 → ❌
- Tradability: 13.999 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json