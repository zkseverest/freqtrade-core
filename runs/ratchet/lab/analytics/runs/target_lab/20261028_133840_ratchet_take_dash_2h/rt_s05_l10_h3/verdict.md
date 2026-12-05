# Target Lab Report: ratchet_take_dash_2h_rt_s05_l10_h3

**Pair:** DASH/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -2.800 | 1.5/2.5 | |
| default | Win Rate | 48.03% | 0.50/0.55 | |
| default | IC | -0.0013 | 0.02/0.04 | |
| default | Stability σ | 7.710 | 1.5/1.0 | |
| default | Tradability | 2389.01% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -2.800 vs 1.5/2.5 → ❌
- Win Rate: 0.480 vs 0.5/0.55 → ❌
- IC: 0.001 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 7.710 vs 1.5/1.0 → ❌
- Tradability: 23.890 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json