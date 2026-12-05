# Target Lab Report: ratchet_take_dash_2h_cvar_h3

**Pair:** DASH/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -1.835 | 1.5/2.5 | |
| default | Win Rate | 48.29% | 0.50/0.55 | |
| default | IC | -0.0373 | 0.02/0.04 | |
| default | Stability σ | 6.567 | 1.5/1.0 | |
| default | Tradability | 1170.81% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -1.835 vs 1.5/2.5 → ❌
- Win Rate: 0.483 vs 0.5/0.55 → ❌
- IC: 0.037 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 6.567 vs 1.5/1.0 → ❌
- Tradability: 11.708 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json