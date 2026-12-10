from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
class DataTransformation:
    def build(self, X):
        nums = X.select_dtypes(include=["number"]).columns.tolist()
        cats = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
        num_pipe = Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())])
        cat_pipe = Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("encoder",OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
        return ColumnTransformer([("numeric",num_pipe,nums),("categorical",cat_pipe,cats)])
