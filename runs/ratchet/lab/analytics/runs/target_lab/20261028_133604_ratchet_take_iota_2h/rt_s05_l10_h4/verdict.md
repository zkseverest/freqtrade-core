# Target Lab Report: ratchet_take_iota_2h_rt_s05_l10_h4

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -3.449 | 1.5/2.5 | |
| default | Win Rate | 47.10% | 0.50/0.55 | |
| default | IC | -0.0047 | 0.02/0.04 | |
| default | Stability σ | 11.479 | 1.5/1.0 | |
| default | Tradability | 2121.43% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -3.449 vs 1.5/2.5 → ❌
- Win Rate: 0.471 vs 0.5/0.55 → ❌
- IC: 0.005 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 11.479 vs 1.5/1.0 → ❌
- Tradability: 21.214 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json