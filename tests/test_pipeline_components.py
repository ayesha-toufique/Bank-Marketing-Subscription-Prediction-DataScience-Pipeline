import pandas as pd
import pytest
from src.data.data_loader import DataLoader
from src.data.data_preparation import DataPreparation
from src.data.data_transformation import DataTransformation

def test_loader_validation(): assert DataLoader.validate(pd.DataFrame({"y":["yes","no"]}),"y")
def test_preparation_removes_duplicates_and_normalizes_target():
    x=pd.DataFrame({"job":["admin","admin"],"y":[" YES "," YES "]})
    out=DataPreparation().run(x,"y"); assert len(out)==1 and out.y.iloc[0]=="yes"
def test_transformation_supports_mixed_columns():
    x=pd.DataFrame({"age":[20,30],"job":["admin","tech"]}); assert DataTransformation().build(x).fit_transform(x).shape[0]==2
def test_loader_rejects_missing_target():
    with pytest.raises(ValueError): DataLoader.validate(pd.DataFrame({"age":[20]}),"y")
