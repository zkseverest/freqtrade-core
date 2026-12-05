# Target Lab Report: ratchet_take_dash_2h_rr_rt_s20_l10_h3

**Pair:** DASH/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -2.404 | 1.5/2.5 | |
| default | Win Rate | 48.79% | 0.50/0.55 | |
| default | IC | -0.0174 | 0.02/0.04 | |
| default | Stability σ | 8.717 | 1.5/1.0 | |
| default | Tradability | 2779.40% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -2.404 vs 1.5/2.5 → ❌
- Win Rate: 0.488 vs 0.5/0.55 → ❌
- IC: 0.017 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 8.717 vs 1.5/1.0 → ❌
- Tradability: 27.794 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json