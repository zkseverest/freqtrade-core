# Target Lab Report: ratchet_take_iota_2h_rr_rt_s30_l10_h4

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -4.201 | 1.5/2.5 | |
| default | Win Rate | 46.69% | 0.50/0.55 | |
| default | IC | -0.0187 | 0.02/0.04 | |
| default | Stability σ | 13.398 | 1.5/1.0 | |
| default | Tradability | 2715.62% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -4.201 vs 1.5/2.5 → ❌
- Win Rate: 0.467 vs 0.5/0.55 → ❌
- IC: 0.019 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 13.398 vs 1.5/1.0 → ❌
- Tradability: 27.156 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json