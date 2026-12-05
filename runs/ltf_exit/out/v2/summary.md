# Скрин признаков v2 (univariate, выравнивание по состоянию; полные таблицы — csv)

## y_stopsoon32: топ-15 по доле пар-лет за полом с тем же знаком (share), years_ok — лет, где ≥ 50 % пар за полом
       label         feature side  pair_years  mean_lift  sign  beyond_floor_same_sign  share  years_ok  mean_floor
y_stopsoon32   m_atr15_atr2h  top         104     0.0332     1                      81  0.779         4      0.0181
y_stopsoon32    m_rng8_atr2h  top         104     0.0288     1                      80  0.769         4      0.0181
y_stopsoon32   m_atr15_atr2h  bot         104    -0.0258    -1                      75  0.721         4      0.0181
y_stopsoon32    m_rng8_atr2h  bot         104    -0.0230    -1                      73  0.702         4      0.0181
y_stopsoon32 v2_atr_vs_trade  bot         104    -0.0163    -1                      45  0.433         1      0.0181
y_stopsoon32 v2_atr_vs_trade  top         104     0.0137     1                      40  0.385         1      0.0181
y_stopsoon32       v2_vwap32  top         104    -0.0143    -1                      39  0.375         1      0.0181
y_stopsoon32     m_atr_ratio  top         104     0.0119     1                      38  0.365         1      0.0181
y_stopsoon32          m_sp15  top         104    -0.0125    -1                      38  0.365         1      0.0181
y_stopsoon32    m_vol_ratio4  top         104     0.0138     1                      38  0.365         0      0.0181
y_stopsoon32         fm_body  bot         104     0.0136     1                      37  0.356         2      0.0181
y_stopsoon32         m_c_e50  top         104    -0.0123    -1                      35  0.337         1      0.0181
y_stopsoon32           m_rsi  top         104    -0.0128    -1                      35  0.337         1      0.0181
y_stopsoon32         m_vol_z  top         104     0.0143     1                      34  0.327         0      0.0181
y_stopsoon32         m_c_e20  top         104    -0.0121    -1                      33  0.317         1      0.0181

## y_bar32: топ-15 по доле пар-лет за полом с тем же знаком (share), years_ok — лет, где ≥ 50 % пар за полом
  label         feature side  pair_years  mean_lift  sign  beyond_floor_same_sign  share  years_ok  mean_floor
y_bar32   m_atr15_atr2h  bot         104    -0.0516    -1                      63  0.606         5      0.0368
y_bar32    m_rng8_atr2h  bot         104    -0.0404    -1                      59  0.567         4      0.0368
y_bar32   fm_prev_break  top         104     0.0231     1                      43  0.413         1      0.0368
y_bar32   m_atr15_atr2h  top         104     0.0262     1                      43  0.413         1      0.0368
y_bar32     v2_fund_pay  bot         104    -0.0223    -1                      41  0.394         0      0.0368
y_bar32     v2_h1_c_e20  bot         104    -0.0253    -1                      41  0.394         1      0.0368
y_bar32 v2_atr_vs_trade  bot         104    -0.0208    -1                      40  0.385         0      0.0368
y_bar32     v2_fund_pay  top         104     0.0255     1                      40  0.385         0      0.0368
y_bar32    m_rng8_atr2h  top         104     0.0226     1                      38  0.365         0      0.0368
y_bar32       v2_vwap96  bot         104    -0.0216    -1                      38  0.365         1      0.0368
y_bar32         m_c_e50  bot         104    -0.0186    -1                      37  0.356         1      0.0368
y_bar32   m_rsi_vs_peak  bot         104    -0.0220    -1                      36  0.346         0      0.0368
y_bar32          h_c_ms  bot         104    -0.0191    -1                      30  0.288         0      0.0368
y_bar32           m_rsi  bot         104    -0.0122    -1                      25  0.240         0      0.0368
y_bar32   m_rsi_vs_peak  top         104     0.0104     1                      23  0.221         0      0.0368

## y_fm_agn: топ-15 по доле пар-лет за полом с тем же знаком (share), years_ok — лет, где ≥ 50 % пар за полом
   label       feature side  pair_years  mean_lift  sign  beyond_floor_same_sign  share  years_ok  mean_floor
y_fm_agn       fm_body  top         104    -0.1031    -1                     104    1.0         5      0.0279
y_fm_agn       fm_body  bot         104     0.2296     1                     104    1.0         5      0.0279
y_fm_agn fm_prev_break  bot         104     0.1179     1                     104    1.0         5      0.0279
y_fm_agn        h_c_ms  top         104     0.0771     1                     104    1.0         5      0.0279
y_fm_agn m_against_run  top         104     0.0619     1                     104    1.0         5      0.0279
y_fm_agn m_big_against  top         104     0.0940     1                     104    1.0         5      0.0279
y_fm_agn        m_body  top         104    -0.0699    -1                     104    1.0         5      0.0279
y_fm_agn        m_body  bot         104     0.1028     1                     104    1.0         5      0.0279
y_fm_agn   m_body_sum2  top         104    -0.0707    -1                     104    1.0         5      0.0279
y_fm_agn   m_body_sum2  bot         104     0.1005     1                     104    1.0         5      0.0279
y_fm_agn        m_ret1  top         104    -0.0699    -1                     104    1.0         5      0.0279
y_fm_agn        m_ret1  bot         104     0.1027     1                     104    1.0         5      0.0279
y_fm_agn        m_ret2  top         104    -0.0708    -1                     104    1.0         5      0.0279
y_fm_agn        m_ret2  bot         104     0.1009     1                     104    1.0         5      0.0279
y_fm_agn        m_ret4  top         104    -0.0730    -1                     104    1.0         5      0.0279

## rem_r: топ-15 по доле пар-лет за полом с тем же знаком (share), years_ok — лет, где ≥ 50 % пар за полом
label              feature side  pair_years  mean_lift  sign  beyond_floor_same_sign  share  years_ok  mean_floor
rem_r          v2_fund_pay  top         104    -0.0357    -1                      45  0.433         1      0.0966
rem_r          v2_fund_pay  bot         104     0.0539     1                      42  0.404         1      0.0966
rem_r        m_atr15_atr2h  top         104     0.0135     1                      32  0.308         0      0.0966
rem_r        m_atr15_atr2h  bot         104     0.0012     1                      28  0.269         0      0.0966
rem_r              m_c_e50  bot         104    -0.0127    -1                      23  0.221         0      0.0966
rem_r         m_rng8_atr2h  bot         104    -0.0014    -1                      23  0.221         0      0.0966
rem_r          v2_h1_c_e20  top         104     0.0174     1                      23  0.221         0      0.0966
rem_r              m_c_e50  top         104     0.0246     1                      22  0.212         0      0.0966
rem_r m_since_flip_against  top         104     0.0225     1                      22  0.212         0      0.0966
rem_r          v2_h1_c_e20  bot         104    -0.0120    -1                      22  0.212         0      0.0966
rem_r              v2_rv32  top         104     0.0165     1                      22  0.212         0      0.0966
rem_r               h_c_ms  top         104     0.0135     1                      21  0.202         0      0.0966
rem_r         m_rng8_atr2h  top         104     0.0050     1                      21  0.202         0      0.0966
rem_r      v2_atr_vs_trade  bot         104     0.0085     1                      21  0.202         0      0.0966
rem_r        m_rsi_vs_peak  bot         104     0.0007     1                      20  0.192         1      0.0966

## Кандидаты в правила выхода (share ≥ 0.5, лет ≥ 3, знак «стоп/против»)
       label       feature side  pair_years  mean_lift  sign  beyond_floor_same_sign  share  years_ok  mean_floor
y_stopsoon32 m_atr15_atr2h  top         104     0.0332     1                      81  0.779         4      0.0181
y_stopsoon32  m_rng8_atr2h  top         104     0.0288     1                      80  0.769         4      0.0181
