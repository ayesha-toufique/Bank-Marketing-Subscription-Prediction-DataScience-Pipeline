import pandas as pd
class ModelComparison:
    def build(self, rows): return pd.DataFrame(rows).sort_values("cv_f1_mean",ascending=False).reset_index(drop=True)
