import pathlib, sys

path = pathlib.Path('/home/ftuser/.local/lib/python3.14/site-packages/datasieve/pipeline.py')
src = path.read_text()

# 1. features_in = [] в __init__
old1 = '        self.feature_list: list = []\n        self.label_list: list = []'
new1 = '        self.feature_list: list = []\n        self.features_in: list = []\n        self.label_list: list = []'

if old1 not in src:
    print("ERROR: patch point 1 not found")
    sys.exit(1)
src = src.replace(old1, new1, 1)

# 2. pass-through когда transform() вызван без fit(): устанавливаем
#    и features_in, и feature_list из входных данных
old2 = (
    '        elif isinstance(X, pd.DataFrame) and not fit:\n'
    '            if list(X.columns) != list(self.features_in):\n'
    '                raise Exception(f"Pipeline expected {self.features_in} but got {X.columns}.")'
)
new2 = (
    '        elif isinstance(X, pd.DataFrame) and not fit:\n'
    '            if not hasattr(self, \'features_in\') or len(self.features_in) == 0:\n'
    '                # Pipeline not fitted (webserver/visualize mode) — pass-through\n'
    '                self.pandas_types = True\n'
    '                self.features_in = X.columns\n'
    '                self.feature_list = list(X.columns)\n'
    '            elif list(X.columns) != list(self.features_in):\n'
    '                raise Exception(f"Pipeline expected {self.features_in} but got {X.columns}.")'
)

if old2 not in src:
    print("ERROR: patch point 2 not found")
    sys.exit(1)
src = src.replace(old2, new2, 1)

path.write_text(src)
print("datasieve Pipeline patched OK")
