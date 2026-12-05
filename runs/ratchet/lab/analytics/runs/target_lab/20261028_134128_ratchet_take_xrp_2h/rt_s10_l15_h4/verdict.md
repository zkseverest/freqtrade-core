# Target Lab Report: ratchet_take_xrp_2h_rt_s10_l15_h4

**Pair:** XRP/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -0.917 | 1.5/2.5 | |
| default | Win Rate | 48.69% | 0.50/0.55 | |
| default | IC | 0.0215 | 0.02/0.04 | |
| default | Stability σ | 9.099 | 1.5/1.0 | |
| default | Tradability | 3206.12% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -0.917 vs 1.5/2.5 → ❌
- Win Rate: 0.487 vs 0.5/0.55 → ❌
- IC: 0.022 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 9.099 vs 1.5/1.0 → ❌
- Tradability: 32.061 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json