# Target Lab Report: ratchet_take_xrp_2h_rr_rt_s30_l10_h3

**Pair:** XRP/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -1.954 | 1.5/2.5 | |
| default | Win Rate | 48.81% | 0.50/0.55 | |
| default | IC | -0.0322 | 0.02/0.04 | |
| default | Stability σ | 8.681 | 1.5/1.0 | |
| default | Tradability | 3222.61% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -1.954 vs 1.5/2.5 → ❌
- Win Rate: 0.488 vs 0.5/0.55 → ❌
- IC: 0.032 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 8.681 vs 1.5/1.0 → ❌
- Tradability: 32.226 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json