# Target Lab Report: ratchet_take_iota_2h_eff_h3

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -4.640 | 1.5/2.5 | |
| default | Win Rate | 45.59% | 0.50/0.55 | |
| default | IC | -0.0379 | 0.02/0.04 | |
| default | Stability σ | 15.139 | 1.5/1.0 | |
| default | Tradability | 2012.61% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -4.640 vs 1.5/2.5 → ❌
- Win Rate: 0.456 vs 0.5/0.55 → ❌
- IC: 0.038 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 15.139 vs 1.5/1.0 → ❌
- Tradability: 20.126 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json