class DataUnderstanding:
    def summarize(self, frame, target):
        return {"rows": int(frame.shape[0]), "columns": int(frame.shape[1]),
                "dtypes": {k:str(v) for k,v in frame.dtypes.items()},
                "missing_values": {k:int(v) for k,v in frame.isna().sum().items()},
                "duplicates": int(frame.duplicated().sum()),
                "target_distribution": {str(k):int(v) for k,v in frame[target].value_counts().items()}}
