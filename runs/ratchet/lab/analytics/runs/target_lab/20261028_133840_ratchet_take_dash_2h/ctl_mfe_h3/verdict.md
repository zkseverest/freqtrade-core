# Target Lab Report: ratchet_take_dash_2h_ctl_mfe_h3

**Pair:** DASH/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -1.808 | 1.5/2.5 | |
| default | Win Rate | 49.41% | 0.50/0.55 | |
| default | IC | -0.0319 | 0.02/0.04 | |
| default | Stability σ | 8.863 | 1.5/1.0 | |
| default | Tradability | 3514.31% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -1.808 vs 1.5/2.5 → ❌
- Win Rate: 0.494 vs 0.5/0.55 → ❌
- IC: 0.032 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 8.863 vs 1.5/1.0 → ❌
- Tradability: 35.143 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json