# Target Lab Report: ratchet_take_ltc_2h_rr_rt_s30_l10_h3

**Pair:** LTC/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -2.095 | 1.5/2.5 | |
| default | Win Rate | 51.17% | 0.50/0.55 | |
| default | IC | -0.0290 | 0.02/0.04 | |
| default | Stability σ | 7.406 | 1.5/1.0 | |
| default | Tradability | 3240.77% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -2.095 vs 1.5/2.5 → ❌
- Win Rate: 0.512 vs 0.5/0.55 → ⚠️
- IC: 0.029 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 7.406 vs 1.5/1.0 → ❌
- Tradability: 32.408 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json