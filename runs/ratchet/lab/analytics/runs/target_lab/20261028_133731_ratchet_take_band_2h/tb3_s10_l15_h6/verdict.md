# Target Lab Report: ratchet_take_band_2h_tb3_s10_l15_h6

**Pair:** BAND/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -4.376 | 1.5/2.5 | |
| default | Win Rate | 48.35% | 0.50/0.55 | |
| default | IC | 0.0183 | 0.02/0.04 | |
| default | Stability σ | 5.072 | 1.5/1.0 | |
| default | Tradability | 1666.44% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -4.376 vs 1.5/2.5 → ❌
- Win Rate: 0.483 vs 0.5/0.55 → ❌
- IC: 0.018 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 5.072 vs 1.5/1.0 → ❌
- Tradability: 16.664 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json