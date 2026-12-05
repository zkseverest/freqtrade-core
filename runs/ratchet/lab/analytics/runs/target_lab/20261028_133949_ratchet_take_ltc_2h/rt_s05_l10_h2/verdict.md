# Target Lab Report: ratchet_take_ltc_2h_rt_s05_l10_h2

**Pair:** LTC/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -2.411 | 1.5/2.5 | |
| default | Win Rate | 50.12% | 0.50/0.55 | |
| default | IC | 0.0001 | 0.02/0.04 | |
| default | Stability σ | 6.648 | 1.5/1.0 | |
| default | Tradability | 3110.46% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -2.411 vs 1.5/2.5 → ❌
- Win Rate: 0.501 vs 0.5/0.55 → ⚠️
- IC: 0.000 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 6.648 vs 1.5/1.0 → ❌
- Tradability: 31.105 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json