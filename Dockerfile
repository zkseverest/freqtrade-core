FROM freqtradeorg/freqtrade:stable_freqaitorch

# Патч datasieve Pipeline: features_in не инициализирован в __init__,
# только в fit(). При вызове transform() без fit() в webserver-режиме
# (визуализация графиков) — AttributеError. Добавляем auto-init.
COPY patch_datasieve.py /tmp/patch_datasieve.py
RUN python3 /tmp/patch_datasieve.py

COPY patch_freqai_predict.py /tmp/patch_freqai_predict.py
RUN python3 /tmp/patch_freqai_predict.py

COPY patch_pair_history.py /tmp/patch_pair_history.py
RUN python3 /tmp/patch_pair_history.py

# Патч XGBoost: early_stopping_rounds + TensorBoard совместимость (XGBoost 3.x)
COPY patch_xgboost_earlystop.py /tmp/patch_xgboost_earlystop.py
RUN python3 /tmp/patch_xgboost_earlystop.py
