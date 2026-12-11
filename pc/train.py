import numpy as np, joblib
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report

data = np.loadtxt("gestures.csv", delimiter=",")
y, X = data[:, 0].astype(int), data[:, 1:]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y)

clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500)
clf.fit(Xtr, ytr)
print(classification_report(yte, clf.predict(Xte)))
joblib.dump(clf, "gesture_model.joblib")