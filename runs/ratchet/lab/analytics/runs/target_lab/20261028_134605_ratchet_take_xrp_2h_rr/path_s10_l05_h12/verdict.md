# Target Lab Report: ratchet_take_xrp_2h_rr_path_s10_l05_h12

**Pair:** XRP/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | 1.975 | 1.5/2.5 | |
| default | Win Rate | 46.63% | 0.50/0.55 | |
| default | IC | -0.0044 | 0.02/0.04 | |
| default | Stability σ | 8.927 | 1.5/1.0 | |
| default | Tradability | 1414.75% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: 1.975 vs 1.5/2.5 → ⚠️
- Win Rate: 0.466 vs 0.5/0.55 → ❌
- IC: 0.004 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 8.927 vs 1.5/1.0 → ❌
- Tradability: 14.148 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json