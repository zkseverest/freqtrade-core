import pathlib, sys

path = pathlib.Path('/freqtrade/freqtrade/freqai/base_models/BaseRegressionModel.py')
src = path.read_text()

old = '        predictions = self.model.predict(dk.data_dictionary["prediction_features"])'
new = (
    '        # Патч: model=None в webserver-режиме (нет сохранённых весов) — возвращаем нули\n'
    '        if self.model is None:\n'
    '            import numpy as _np\n'
    '            n = len(dk.data_dictionary["prediction_features"])\n'
    '            pred_df = DataFrame(\n'
    '                _np.zeros((n, len(dk.label_list))),\n'
    '                columns=dk.label_list\n'
    '            )\n'
    '            return pred_df, _np.zeros(n, dtype=int)\n'
    '        predictions = self.model.predict(dk.data_dictionary["prediction_features"])'
)

if old not in src:
    print("ERROR: patch point not found in BaseRegressionModel.py")
    sys.exit(1)

src = src.replace(old, new, 1)
path.write_text(src)
print("BaseRegressionModel.predict patched OK")
