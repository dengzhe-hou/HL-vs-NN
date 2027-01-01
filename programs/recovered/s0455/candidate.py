from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

class Classifier:
    def fit(self,X_train,y_train,seed):
        self.vec=TfidfVectorizer(sublinear_tf=True,ngram_range=(1,7),max_features=1000000)
        self.svm=LinearSVC(C=10.0,dual=True,random_state=seed)
        self.svm.fit(self.vec.fit_transform(X_train),y_train)
    def predict(self,X):
        return self.svm.predict(self.vec.transform(X))
