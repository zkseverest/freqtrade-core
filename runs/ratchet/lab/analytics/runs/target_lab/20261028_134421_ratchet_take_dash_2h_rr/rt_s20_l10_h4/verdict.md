# Target Lab Report: ratchet_take_dash_2h_rr_rt_s20_l10_h4

**Pair:** DASH/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -2.274 | 1.5/2.5 | |
| default | Win Rate | 48.64% | 0.50/0.55 | |
| default | IC | -0.0076 | 0.02/0.04 | |
| default | Stability σ | 8.517 | 1.5/1.0 | |
| default | Tradability | 2776.95% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -2.274 vs 1.5/2.5 → ❌
- Win Rate: 0.486 vs 0.5/0.55 → ❌
- IC: 0.008 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 8.517 vs 1.5/1.0 → ❌
- Tradability: 27.770 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json