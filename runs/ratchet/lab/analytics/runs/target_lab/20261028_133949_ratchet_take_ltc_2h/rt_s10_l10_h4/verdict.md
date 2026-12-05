# Target Lab Report: ratchet_take_ltc_2h_rt_s10_l10_h4

**Pair:** LTC/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -1.648 | 1.5/2.5 | |
| default | Win Rate | 50.49% | 0.50/0.55 | |
| default | IC | -0.0035 | 0.02/0.04 | |
| default | Stability σ | 7.349 | 1.5/1.0 | |
| default | Tradability | 3282.81% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -1.648 vs 1.5/2.5 → ❌
- Win Rate: 0.505 vs 0.5/0.55 → ⚠️
- IC: 0.003 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 7.349 vs 1.5/1.0 → ❌
- Tradability: 32.828 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json