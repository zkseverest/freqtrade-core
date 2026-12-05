# Target Lab Report: ratchet_take_dash_2h_rt_s10_l20_h6

**Pair:** DASH/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -1.913 | 1.5/2.5 | |
| default | Win Rate | 48.20% | 0.50/0.55 | |
| default | IC | 0.0308 | 0.02/0.04 | |
| default | Stability σ | 9.256 | 1.5/1.0 | |
| default | Tradability | 2682.80% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -1.913 vs 1.5/2.5 → ❌
- Win Rate: 0.482 vs 0.5/0.55 → ❌
- IC: 0.031 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 9.256 vs 1.5/1.0 → ❌
- Tradability: 26.828 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json