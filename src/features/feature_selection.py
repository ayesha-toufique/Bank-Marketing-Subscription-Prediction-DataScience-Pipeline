from sklearn.feature_selection import SelectPercentile, chi2
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline
class FeatureSelection:
    # Chi-square scores are calculated after non-negative min-max scaling.
    def build(self): return Pipeline([("non_negative", MinMaxScaler()), ("select", SelectPercentile(score_func=chi2, percentile=80))])
