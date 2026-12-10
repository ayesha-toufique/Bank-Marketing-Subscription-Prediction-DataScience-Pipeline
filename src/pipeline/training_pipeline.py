from pathlib import Path
import json, yaml, joblib
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from src.data.data_collection import DataCollector
from src.data.data_loader import DataLoader
from src.data.data_preparation import DataPreparation
from src.data.data_understanding import DataUnderstanding
from src.data.data_transformation import DataTransformation
from src.data.data_split import DataSplit
from src.features.feature_selection import FeatureSelection
from src.models.model_factory import ModelFactory
from src.models.model_training import ModelTraining
from src.models.model_evaluation import ModelEvaluation
from src.models.model_comparison import ModelComparison

class TrainingPipeline:
    def __init__(self, config_path):
        with open(config_path,encoding="utf-8") as f: self.cfg=yaml.safe_load(f)
    def run(self):
        d,p,t=self.cfg["data"],self.cfg["paths"],self.cfg["training"]
        raw=Path(p["raw_data"]); raw.mkdir(parents=True,exist_ok=True)
        csv=raw/d["csv_name"]
        if not csv.exists():
            collector=DataCollector(d["url"],raw/d["archive_name"]); collector.download(); csv=collector.extract(raw)
        frame=DataLoader(csv).load(); frame=DataPreparation().run(frame,d["target"])
        output=Path(p["outputs"]); output.mkdir(parents=True,exist_ok=True)
        with (output/"data_summary.json").open("w",encoding="utf-8") as f: json.dump(DataUnderstanding().summarize(frame,d["target"]),f,indent=2)
        # EDA and feature association tables are produced without displaying figures.
        frame.drop(columns=[d["target"]]).describe(include="all").to_csv(output/"dataset_description.csv")
        y=frame[d["target"]].map({"no":0,"yes":1}); X=frame.drop(columns=[d["target"]]+d.get("drop_columns",[]),errors="ignore")
        X_train,X_test,y_train,y_test=DataSplit().split(X,y,t["test_size"],t["random_state"])
        pre=DataTransformation().build(X_train); selector=FeatureSelection().build()
        cv=StratifiedKFold(n_splits=t["cv_folds"],shuffle=True,random_state=t["random_state"])
        rows=[]; fitted={}; factory=ModelFactory(); trainer=ModelTraining(); evaluator=ModelEvaluation()
        for name,est in factory.create(self.cfg["models"],t["random_state"]).items():
            pipe=Pipeline([("transform",pre),("feature_selection",selector),("classifier",est)])
            scores=cross_val_score(pipe,X_train,y_train,cv=cv,scoring=t["scoring"],n_jobs=-1)
            trained=trainer.fit(pre,selector,est,X_train,y_train); metrics=evaluator.evaluate(trained,X_test,y_test)
            rows.append({"model":name,"cv_f1_mean":float(scores.mean()),"cv_f1_std":float(scores.std()),**{k:metrics[k] for k in ["accuracy","precision","recall","f1","roc_auc"]}}); fitted[name]=trained
        comparison=ModelComparison().build(rows); comparison.to_csv(output/"model_comparison.csv",index=False)
        best_name=comparison.iloc[0]["model"]; best_model=fitted[best_name]
        # Grid-search each model family on the training partition only, then compare tuned models.
        tuned=[]
        grids={"Random Forest":{"classifier__n_estimators":[100,150],"classifier__max_depth":[12,None]},"Gradient Boosting":{"classifier__n_estimators":[80,120],"classifier__learning_rate":[0.05,0.1]},"Decision Tree":{"classifier__max_depth":[8,12,None]},"Logistic Regression":{"classifier__C":[0.5,1.0,2.0]}}
        for name,est in factory.create(self.cfg["models"],t["random_state"]).items():
            base=Pipeline([("transform",pre),("feature_selection",selector),("classifier",est)])
            search=GridSearchCV(base,grids[name],cv=cv,scoring=t["scoring"],n_jobs=-1)
            search.fit(X_train,y_train); model=search.best_estimator_; m=evaluator.evaluate(model,X_test,y_test)
            tuned.append({"model":name,"best_params":search.best_params_,**m})
            if name==best_name: best_model=model
        with (output/"tuned_model_results.json").open("w",encoding="utf-8") as f: json.dump(tuned,f,indent=2)
        final_metrics=evaluator.evaluate(best_model,X_test,y_test)
        with (output/"best_model_metrics.json").open("w",encoding="utf-8") as f: json.dump({"best_model":best_name,**final_metrics},f,indent=2)
        joblib.dump(best_model,output/"best_model.joblib")
        return {"comparison":comparison,"best_model_name":best_name,"metrics":final_metrics}
