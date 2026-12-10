from sklearn.model_selection import train_test_split
class DataSplit:
    def split(self, X, y, test_size, random_state):
        return train_test_split(X,y,test_size=test_size,random_state=random_state,stratify=y)
