# Target Lab Report: ratchet_take_xrp_2h_rt_s10_l10_h3

**Pair:** XRP/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -2.055 | 1.5/2.5 | |
| default | Win Rate | 48.56% | 0.50/0.55 | |
| default | IC | 0.0087 | 0.02/0.04 | |
| default | Stability σ | 8.710 | 1.5/1.0 | |
| default | Tradability | 3295.81% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -2.055 vs 1.5/2.5 → ❌
- Win Rate: 0.486 vs 0.5/0.55 → ❌
- IC: 0.009 vs 0.02/0.04 → ❌
- Stability σ(Sharpe): 8.710 vs 1.5/1.0 → ❌
- Tradability: 32.958 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json