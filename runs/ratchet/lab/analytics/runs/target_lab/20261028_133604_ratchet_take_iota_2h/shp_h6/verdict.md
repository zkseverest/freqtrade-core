# Target Lab Report: ratchet_take_iota_2h_shp_h6

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -3.934 | 1.5/2.5 | |
| default | Win Rate | 45.99% | 0.50/0.55 | |
| default | IC | -0.0255 | 0.02/0.04 | |
| default | Stability σ | 14.192 | 1.5/1.0 | |
| default | Tradability | 842.45% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -3.934 vs 1.5/2.5 → ❌
- Win Rate: 0.460 vs 0.5/0.55 → ❌
- IC: 0.025 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 14.192 vs 1.5/1.0 → ❌
- Tradability: 8.424 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json