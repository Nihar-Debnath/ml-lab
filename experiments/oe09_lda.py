# pip install numpy scipy pandas matplotlib scikit-learn
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

lda = LinearDiscriminantAnalysis().fit(X_train, y_train)
print("Accuracy:", accuracy_score(y_test, lda.predict(X_test)))

X2 = LinearDiscriminantAnalysis(n_components=2).fit_transform(X, y)   # reduce 4D -> 2D
plt.scatter(X2[:, 0], X2[:, 1], c=y)
plt.xlabel("LD1"); plt.ylabel("LD2")
plt.show()
