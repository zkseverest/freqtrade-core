# Target Lab Report: ratchet_take_iota_2h_ctl_mfe_h4

**Pair:** IOTA/USDT:USDT  
**Timeframe:** 2h  
**Timerange:** 20210101-20260901  

## Decision: **ARCHIVE**

## Metrics

| Variant | Metric | Value | Threshold | Pass |
|---------|--------|-------|-----------|------|
| default | Oracle Sharpe | -3.591 | 1.5/2.5 | |
| default | Win Rate | 46.92% | 0.50/0.55 | |
| default | IC | -0.0240 | 0.02/0.04 | |
| default | Stability σ | 13.256 | 1.5/1.0 | |
| default | Tradability | 3504.66% | 0.25/0.40 | |

## Reasoning
- Oracle Sharpe: -3.591 vs 1.5/2.5 → ❌
- Win Rate: 0.469 vs 0.5/0.55 → ❌
- IC: 0.024 vs 0.02/0.04 → ⚠️
- Stability σ(Sharpe): 13.256 vs 1.5/1.0 → ❌
- Tradability: 35.047 vs 0.25/0.4 → ✅

## Next Steps
- Сохранить идею в архив, текущая гипотеза не подтверждена
- Поискать альтернативные источники сигнала
- Рассмотреть комбинацию с другими индикаторами

## Artifacts
- distribution.png
- oracle_equity.png
- metrics.json