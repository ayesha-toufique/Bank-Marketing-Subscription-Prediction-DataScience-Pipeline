class DataPreparation:
    def run(self, frame, target):
        frame = frame.copy(); frame.columns = frame.columns.str.strip()
        frame = frame.drop_duplicates().dropna(subset=[target])
        frame[target] = frame[target].astype(str).str.strip().str.lower()
        invalid = set(frame[target].unique()) - {"yes", "no"}
        if invalid: raise ValueError(f"Unexpected target labels: {invalid}")
        return frame
