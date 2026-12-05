# Target Lab Report: ratchet_take_xrp_2h_rt_s05_l10_h3

**Pair:** XRP/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -2.214 | 1.5/2.5 | |
| default | Win Rate | 47.93% | 0.50/0.55 | |
| default | IC | 0.0005 | 0.02/0.04 | |
| default | Stability σ | 8.004 | 1.5/1.0 | |
| default | Tradability | 2846.09% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -2.214 vs 1.5/2.5 → ❌
- Win Rate: 0.479 vs 0.5/0.55 → ❌
- IC: 0.001 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 8.004 vs 1.5/1.0 → ❌
- Tradability: 28.461 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json