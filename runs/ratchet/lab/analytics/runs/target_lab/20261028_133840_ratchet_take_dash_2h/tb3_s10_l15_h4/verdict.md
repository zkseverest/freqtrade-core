# Target Lab Report: ratchet_take_dash_2h_tb3_s10_l15_h4

**Pair:** DASH/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -0.830 | 1.5/2.5 | |
| default | Win Rate | 49.44% | 0.50/0.55 | |
| default | IC | 0.0300 | 0.02/0.04 | |
| default | Stability σ | 7.386 | 1.5/1.0 | |
| default | Tradability | 1440.30% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -0.830 vs 1.5/2.5 → ❌
- Win Rate: 0.494 vs 0.5/0.55 → ❌
- IC: 0.030 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 7.386 vs 1.5/1.0 → ❌
- Tradability: 14.403 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json