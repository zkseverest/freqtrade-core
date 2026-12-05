# Target Lab Report: ratchet_take_band_2h_rt_s05_l10_h3

**Pair:** BAND/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -4.573 | 1.5/2.5 | |
| default | Win Rate | 48.46% | 0.50/0.55 | |
| default | IC | -0.0009 | 0.02/0.04 | |
| default | Stability σ | 3.555 | 1.5/1.0 | |
| default | Tradability | 2085.73% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -4.573 vs 1.5/2.5 → ❌
- Win Rate: 0.485 vs 0.5/0.55 → ❌
- IC: 0.001 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 3.555 vs 1.5/1.0 → ❌
- Tradability: 20.857 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json