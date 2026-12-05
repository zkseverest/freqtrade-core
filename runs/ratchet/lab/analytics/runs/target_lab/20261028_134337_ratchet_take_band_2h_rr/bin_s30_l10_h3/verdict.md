# Target Lab Report: ratchet_take_band_2h_rr_bin_s30_l10_h3

**Pair:** BAND/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -0.635 | 1.5/2.5 | |
| default | Win Rate | 45.91% | 0.50/0.55 | |
| default | IC | 0.0577 | 0.02/0.04 | |
| default | Stability σ | 5.609 | 1.5/1.0 | |
| default | Tradability | 0.00% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -0.635 vs 1.5/2.5 → ❌
- Win Rate: 0.459 vs 0.5/0.55 → ❌
- IC: 0.058 vs 0.02/0.04 → ✅
- Stability σ(Sharpe): 5.609 vs 1.5/1.0 → ❌
- Tradability: 0.000 vs 0.25/0.4 → ❌

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json