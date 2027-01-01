from sklearn.ensemble import HistGradientBoostingClassifier

class Classifier:
    def fit(self,X_train,y_train,seed):
        self.tree=HistGradientBoostingClassifier(learning_rate=0.05,max_leaf_nodes=63,min_samples_leaf=20,max_iter=2000,early_stopping=True,validation_fraction=.1,n_iter_no_change=50,random_state=seed)
        self.tree.fit(X_train,y_train)
    def predict(self,X):
        return self.tree.predict(X)
