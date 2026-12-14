# pip install numpy scipy pandas matplotlib scikit-learn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# Helper: draws decision regions using 2 features (used by KNN and SVM graphs)
def plot_regions(model, X, y, title):
    X = X[:, :2]                                  # first 2 features only
    model.fit(X, y)
    xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 200),
                         np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 200))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3)            # coloured regions
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolor="k")
    plt.xlabel("Feature 1"); plt.ylabel("Feature 2"); plt.title(title)
    plt.show()

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

model = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
print("Accuracy:", accuracy_score(y_test, model.predict(X_test)))
print("Confusion matrix:\n", confusion_matrix(y_test, model.predict(X_test)))

# Graph: KNN classification regions (uses first 2 features)
plot_regions(KNeighborsClassifier(n_neighbors=5), X, y, "KNN decision regions")
