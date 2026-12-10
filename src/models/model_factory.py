from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
class ModelFactory:
    def create(self, cfg, seed):
        return {
          "Logistic Regression": LogisticRegression(max_iter=cfg["logistic_regression"]["max_iter"],class_weight="balanced",random_state=seed),
          "Decision Tree": DecisionTreeClassifier(**cfg["decision_tree"],class_weight="balanced",random_state=seed),
          "Random Forest": RandomForestClassifier(**cfg["random_forest"],class_weight="balanced",random_state=seed,n_jobs=-1),
          "Gradient Boosting": GradientBoostingClassifier(**cfg["gradient_boosting"],random_state=seed)}
