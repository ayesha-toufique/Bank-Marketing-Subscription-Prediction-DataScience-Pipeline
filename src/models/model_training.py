from sklearn.pipeline import Pipeline
class ModelTraining:
    def fit(self, preprocessor, selector, estimator, X, y):
        model = Pipeline([("transform",preprocessor),("feature_selection",selector),("classifier",estimator)])
        return model.fit(X,y)
