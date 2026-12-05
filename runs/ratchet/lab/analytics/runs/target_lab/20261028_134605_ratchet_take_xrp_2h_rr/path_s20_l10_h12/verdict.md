# Target Lab Report: ratchet_take_xrp_2h_rr_path_s20_l10_h12

**Pair:** XRP/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -1.124 | 1.5/2.5 | |
| default | Win Rate | 48.43% | 0.50/0.55 | |
| default | IC | -0.0213 | 0.02/0.04 | |
| default | Stability σ | 8.761 | 1.5/1.0 | |
| default | Tradability | 2539.92% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -1.124 vs 1.5/2.5 → ❌
- Win Rate: 0.484 vs 0.5/0.55 → ❌
- IC: 0.021 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 8.761 vs 1.5/1.0 → ❌
- Tradability: 25.399 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json