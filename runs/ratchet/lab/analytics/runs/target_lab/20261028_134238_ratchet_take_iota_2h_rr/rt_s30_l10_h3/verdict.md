# Target Lab Report: ratchet_take_iota_2h_rr_rt_s30_l10_h3

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -4.084 | 1.5/2.5 | |
| default | Win Rate | 46.63% | 0.50/0.55 | |
| default | IC | -0.0218 | 0.02/0.04 | |
| default | Stability σ | 13.556 | 1.5/1.0 | |
| default | Tradability | 2732.53% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -4.084 vs 1.5/2.5 → ❌
- Win Rate: 0.466 vs 0.5/0.55 → ❌
- IC: 0.022 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 13.556 vs 1.5/1.0 → ❌
- Tradability: 27.325 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json