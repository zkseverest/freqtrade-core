# Target Lab Report: ratchet_take_xrp_2h_rr_rt_s20_l10_h4

**Pair:** XRP/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -1.843 | 1.5/2.5 | |
| default | Win Rate | 48.58% | 0.50/0.55 | |
| default | IC | -0.0103 | 0.02/0.04 | |
| default | Stability σ | 9.160 | 1.5/1.0 | |
| default | Tradability | 3216.43% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -1.843 vs 1.5/2.5 → ❌
- Win Rate: 0.486 vs 0.5/0.55 → ❌
- IC: 0.010 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 9.160 vs 1.5/1.0 → ❌
- Tradability: 32.164 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json