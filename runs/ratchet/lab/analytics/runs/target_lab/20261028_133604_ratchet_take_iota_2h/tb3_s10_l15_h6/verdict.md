# Target Lab Report: ratchet_take_iota_2h_tb3_s10_l15_h6

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -3.013 | 1.5/2.5 | |
| default | Win Rate | 47.60% | 0.50/0.55 | |
| default | IC | 0.0251 | 0.02/0.04 | |
| default | Stability σ | 11.606 | 1.5/1.0 | |
| default | Tradability | 1859.26% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -3.013 vs 1.5/2.5 → ❌
- Win Rate: 0.476 vs 0.5/0.55 → ❌
- IC: 0.025 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 11.606 vs 1.5/1.0 → ❌
- Tradability: 18.593 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json