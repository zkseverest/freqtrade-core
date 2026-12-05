# Target Lab Report: ratchet_take_dash_2h_rr_rt_s10_l05_h4

**Pair:** DASH/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -3.499 | 1.5/2.5 | |
| default | Win Rate | 47.28% | 0.50/0.55 | |
| default | IC | -0.0146 | 0.02/0.04 | |
| default | Stability σ | 6.218 | 1.5/1.0 | |
| default | Tradability | 2164.58% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -3.499 vs 1.5/2.5 → ❌
- Win Rate: 0.473 vs 0.5/0.55 → ❌
- IC: 0.015 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 6.218 vs 1.5/1.0 → ❌
- Tradability: 21.646 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json