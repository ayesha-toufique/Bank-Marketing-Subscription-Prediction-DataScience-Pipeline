from pathlib import Path
import joblib, pandas as pd
class BankMarketingPredictor:
    def __init__(self,model_path="outputs/best_model.joblib"):
        path=Path(model_path)
        if not path.exists(): raise FileNotFoundError("Run python main.py to train the model first")
        self.model=joblib.load(path)
    def predict(self,customer):
        row=pd.DataFrame([customer]); label=int(self.model.predict(row)[0]); probability=float(self.model.predict_proba(row)[0,1])
        return {"prediction":"yes" if label else "no","subscription_probability":round(probability,4)}
