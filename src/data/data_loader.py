from pathlib import Path
import pandas as pd
class DataLoader:
    def __init__(self, path, separator=";"): self.path, self.separator = Path(path), separator
    def load(self):
        if not self.path.exists(): raise FileNotFoundError(f"Dataset not found: {self.path}")
        frame = pd.read_csv(self.path, sep=self.separator); self.validate(frame, "y"); return frame
    @staticmethod
    def validate(frame, target):
        if frame.empty: raise ValueError("Dataset is empty")
        if target not in frame: raise ValueError(f"Target column {target!r} is missing")
        if frame[target].isna().any(): raise ValueError("Target contains missing values")
        return True
