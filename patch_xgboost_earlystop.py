"""
Патч: XGBoost early stopping + TensorBoard совместимость.

Проблема: в XGBoost 3.x early_stopping_rounds создаёт внутренний EarlyStopping callback.
model.set_params(callbacks=[TBCallback]) перезаписывает ВСЕ callbacks → EarlyStopping теряется.

Решение: извлекаем early_stopping_rounds из params, создаём xgboost.callback.EarlyStopping
явно и передаём оба callback'а вместе.
"""
import re
from pathlib import Path

MODELS_DIR = Path("/freqtrade/freqtrade/freqai/prediction_models")

OLD_BLOCK = '''\
        model = XGBRegressor(**self.model_training_parameters)

        model.set_params(callbacks=[TBCallback(dk.data_path)])
        model.fit(
            X=X,
            y=y,
            sample_weight=sample_weight,
            eval_set=eval_set,
            sample_weight_eval_set=eval_weights,
            xgb_model=xgb_model,
        )
        # set the callbacks to empty so that we can serialize to disk later
        model.set_params(callbacks=[])'''

NEW_BLOCK = '''\
        # Извлекаем early_stopping_rounds отдельно: в XGBoost 3.x он создаёт
        # внутренний callback, который теряется при model.set_params(callbacks=[...])
        _params = dict(self.model_training_parameters)
        _early_stopping_rounds = _params.pop("early_stopping_rounds", None)

        model = XGBRegressor(**_params)

        # Собираем callbacks: TensorBoard + EarlyStopping (если задан и есть eval_set)
        _callbacks = [TBCallback(dk.data_path)]
        if _early_stopping_rounds and eval_set is not None:
            from xgboost.callback import EarlyStopping as _XGBEarlyStopping
            _callbacks.append(_XGBEarlyStopping(rounds=_early_stopping_rounds, save_best=True))

        model.set_params(callbacks=_callbacks)
        model.fit(
            X=X,
            y=y,
            sample_weight=sample_weight,
            eval_set=eval_set,
            sample_weight_eval_set=eval_weights,
            xgb_model=xgb_model,
        )
        # Очищаем callbacks перед сохранением на диск
        model.set_params(callbacks=[])'''

targets = [
    MODELS_DIR / "XGBoostRegressor.py",
    MODELS_DIR / "XGBoostRegressorMultiTarget.py",
]

for path in targets:
    content = path.read_text()
    if OLD_BLOCK not in content:
        print(f"SKIP (уже пропатчен или изменился): {path.name}")
        continue
    patched = content.replace(OLD_BLOCK, NEW_BLOCK, 1)
    path.write_text(patched)
    print(f"OK: {path.name}")

print("Патч применён.")
