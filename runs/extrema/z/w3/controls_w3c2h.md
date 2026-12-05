# Extrema цикл 3 — контроли z2 `w3c2h`: средний PnL сделки (USDT) по годам против p50 / p95 плацебо (а) случайные входы (200), (б) случайный фильтр той же доли — сигналы того же узла без креста (200), (в) ряды, перемешанные блоками 5 дней (200)

| узел | год | N | средний | (а) p50 / p95 | (б) p50 / p95 | (в) p50 / p95 |
|---|---|---|---|---|---|---|
| `z=Z1|v=M:e200_4h,rt:fake,tr:c|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2022 | 496 | +1.19 | +0.49 / +1.91 | +3.51 / +4.21 ⚠️<p50 | +0.33 / +1.88 |
| `z=Z1|v=M:e200_4h,rt:fake,tr:c|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2023 | 489 | -0.23 | -0.81 / +0.18 | -0.56 / +0.07 | -1.90 / -0.93 ✅ |
| `z=Z1|v=M:e200_4h,rt:fake,tr:c|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2024 | 499 | +0.85 | -0.41 / +0.95 | +1.60 / +2.30 ⚠️<p50 | -0.90 / +0.28 ✅ |
| `z=Z1|v=M:e200_4h,rt:fake,tr:c|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2025 | 521 | +3.34 | +0.25 / +1.48 ✅ | +2.10 / +2.76 ✅ | +1.19 / +2.23 ✅ |
| `z=Z1|v=M:e200_4h,rt:fake,tr:c|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2026 | 473 | +1.26 | +0.10 / +1.14 ✅ | +0.55 / +1.07 ✅ | -0.12 / +0.91 ✅ |
| `z=Z1|v=M:e200_4h,rt:fake,tr:c|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | IS | 2005 | +1.32 | -0.07 / +0.54 ✅ | +1.65 / +1.98 ⚠️<p50 | -0.20 / +0.36 ✅ |
| `z=Z1|v=M:e200_4h,rt:fake,tr:c|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | итог | | | ≥ p95 лет 1/4, IS ✅ | ≥ p95 лет 1/4, IS ✗ | ≥ p95 лет 3/4, IS ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:c|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2022 | 805 | +3.33 | +0.68 / +1.85 ✅ | — | +1.31 / +2.28 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:c|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2023 | 930 | -0.91 | -0.90 / -0.20 ⚠️<p50 | — | -2.27 / -1.58 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:c|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2024 | 1078 | +1.30 | -0.39 / +0.52 ✅ | — | -0.52 / +0.26 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:c|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2025 | 1112 | +1.82 | +0.54 / +1.44 ✅ | — | +0.71 / +1.56 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:c|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2026 | 846 | +0.70 | +0.00 / +0.84 | — | +0.14 / +1.03 |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:c|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | IS | 3925 | +1.34 | -0.00 / +0.42 ✅ | — | -0.17 / +0.19 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:c|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | итог | | | ≥ p95 лет 3/4, IS ✅ | ≥ p95 лет 0/4, IS ✗ | ≥ p95 лет 4/4, IS ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:b|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2022 | 714 | +4.88 | +0.89 / +2.37 ✅ | — | +1.43 / +2.55 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:b|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2023 | 810 | -1.21 | -1.13 / -0.23 ⚠️<p50 | — | -2.86 / -1.97 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:b|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2024 | 917 | +1.55 | -0.44 / +0.56 ✅ | — | -0.61 / +0.27 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:b|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2025 | 984 | +2.23 | +0.72 / +1.82 ✅ | — | +0.77 / +1.91 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:b|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2026 | 741 | +0.32 | -0.11 / +0.92 | — | +0.17 / +1.19 |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:b|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | IS | 3425 | +1.79 | +0.02 / +0.52 ✅ | — | -0.34 / +0.14 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:b|tf=2h|sd=S|st=struct|tp=r2|bh=480|lim=0` | итог | | | ≥ p95 лет 3/4, IS ✅ | ≥ p95 лет 0/4, IS ✗ | ≥ p95 лет 4/4, IS ✅ |
