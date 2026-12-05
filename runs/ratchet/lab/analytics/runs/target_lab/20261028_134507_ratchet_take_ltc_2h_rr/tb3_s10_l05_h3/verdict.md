# Target Lab Report: ratchet_take_ltc_2h_rr_tb3_s10_l05_h3

**Pair:** LTC/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -2.924 | 1.5/2.5 | |
| default | Win Rate | 48.33% | 0.50/0.55 | |
| default | IC | -0.0222 | 0.02/0.04 | |
| default | Stability σ | 5.140 | 1.5/1.0 | |
| default | Tradability | 4012.11% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -2.924 vs 1.5/2.5 → ❌
- Win Rate: 0.483 vs 0.5/0.55 → ❌
- IC: 0.022 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 5.140 vs 1.5/1.0 → ❌
- Tradability: 40.121 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json