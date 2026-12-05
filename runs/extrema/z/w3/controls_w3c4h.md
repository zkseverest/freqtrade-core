# Extrema цикл 3 — контроли z2 `w3c4h`: средний PnL сделки (USDT) по годам против p50 / p95 плацебо (а) случайные входы (200), (б) случайный фильтр той же доли — сигналы того же узла без креста (200), (в) ряды, перемешанные блоками 5 дней (200)

| узел | год | N | средний | (а) p50 / p95 | (б) p50 / p95 | (в) p50 / p95 |
|---|---|---|---|---|---|---|
| `z=Z1|v=M:e200_4h,rt:fake,tr:c|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2022 | 355 | +3.50 | +1.37 / +3.32 ✅ | +5.99 / +7.27 ⚠️<p50 | +1.38 / +3.43 ✅ |
| `z=Z1|v=M:e200_4h,rt:fake,tr:c|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2023 | 338 | -1.48 | -1.58 / -0.13 | -1.04 / -0.15 ⚠️<p50 | -3.09 / -1.50 ✅ |
| `z=Z1|v=M:e200_4h,rt:fake,tr:c|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2024 | 341 | +1.51 | -0.41 / +1.51 ✅ | +2.25 / +3.40 ⚠️<p50 | -1.32 / +0.50 ✅ |
| `z=Z1|v=M:e200_4h,rt:fake,tr:c|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2025 | 375 | +6.34 | +1.26 / +3.27 ✅ | +4.33 / +5.48 ✅ | +2.01 / +3.81 ✅ |
| `z=Z1|v=M:e200_4h,rt:fake,tr:c|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2026 | 341 | +1.04 | -0.37 / +1.01 ✅ | +0.42 / +1.22 | +0.13 / +1.81 |
| `z=Z1|v=M:e200_4h,rt:fake,tr:c|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | IS | 1409 | +2.58 | +0.24 / +1.09 ✅ | +2.91 / +3.46 ⚠️<p50 | -0.10 / +0.80 ✅ |
| `z=Z1|v=M:e200_4h,rt:fake,tr:c|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | итог | | | ≥ p95 лет 3/4, IS ✅ | ≥ p95 лет 1/4, IS ✗ | ≥ p95 лет 4/4, IS ✅ |
| `z=Z1|v=M:e200_4h,rt:fake,fw:6|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2022 | 350 | +3.51 | +1.28 / +3.51 ✅ | +5.88 / +7.00 ⚠️<p50 | +1.54 / +4.07 |
| `z=Z1|v=M:e200_4h,rt:fake,fw:6|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2023 | 332 | -1.99 | -1.49 / +0.28 ⚠️<p50 | -1.40 / -0.66 ⚠️<p50 | -3.19 / -1.70 |
| `z=Z1|v=M:e200_4h,rt:fake,fw:6|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2024 | 328 | +1.69 | -0.60 / +1.60 ✅ | +1.65 / +2.57 | -1.12 / +0.66 ✅ |
| `z=Z1|v=M:e200_4h,rt:fake,fw:6|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2025 | 370 | +7.12 | +1.36 / +3.07 ✅ | +4.56 / +5.42 ✅ | +2.17 / +4.09 ✅ |
| `z=Z1|v=M:e200_4h,rt:fake,fw:6|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2026 | 341 | +1.38 | -0.30 / +1.25 ✅ | +0.78 / +1.38 ✅ | +0.11 / +1.97 |
| `z=Z1|v=M:e200_4h,rt:fake,fw:6|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | IS | 1380 | +2.72 | +0.14 / +1.12 ✅ | +2.73 / +3.19 ⚠️<p50 | +0.11 / +1.00 ✅ |
| `z=Z1|v=M:e200_4h,rt:fake,fw:6|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | итог | | | ≥ p95 лет 3/4, IS ✅ | ≥ p95 лет 1/4, IS ✗ | ≥ p95 лет 2/4, IS ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:c|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2022 | 613 | +5.49 | +1.17 / +2.68 ✅ | — | +2.58 / +3.74 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:c|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2023 | 690 | -1.31 | -1.66 / -0.68 | — | -3.14 / -1.99 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:c|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2024 | 782 | +1.54 | -0.57 / +0.75 ✅ | — | -1.24 / -0.17 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:c|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2025 | 791 | +4.28 | +1.54 / +2.73 ✅ | — | +1.36 / +2.87 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:c|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2026 | 635 | +0.51 | -0.32 / +0.95 | — | +0.48 / +1.83 |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:c|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | IS | 2876 | +2.45 | +0.08 / +0.87 ✅ | — | -0.22 / +0.49 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:c|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | итог | | | ≥ p95 лет 3/4, IS ✅ | ≥ p95 лет 0/4, IS ✗ | ≥ p95 лет 4/4, IS ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:b,fw:6|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2022 | 537 | +8.75 | +1.58 / +3.76 ✅ | — | +3.31 / +5.25 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:b,fw:6|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2023 | 592 | -1.72 | -2.04 / -0.78 | — | -3.69 / -2.36 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:b,fw:6|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2024 | 676 | +2.16 | -0.68 / +0.94 ✅ | — | -1.79 / -0.42 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:b,fw:6|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2025 | 699 | +4.71 | +2.07 / +3.68 ✅ | — | +1.32 / +3.00 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:b,fw:6|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | 2026 | 549 | +0.80 | -0.49 / +1.03 | — | +0.54 / +2.05 |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:b,fw:6|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | IS | 2504 | +3.37 | +0.23 / +1.15 ✅ | — | -0.28 / +0.60 ✅ |
| `z=Z1|v=M:e200_4h,rg:off,rt:fake,tr:b,fw:6|tf=4h|sd=S|st=struct|tp=r2|bh=480|lim=0` | итог | | | ≥ p95 лет 3/4, IS ✅ | ≥ p95 лет 0/4, IS ✗ | ≥ p95 лет 4/4, IS ✅ |
