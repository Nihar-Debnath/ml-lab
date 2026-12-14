# pip install numpy scipy pandas matplotlib scikit-learn
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

models = {"Logistic Regression": LogisticRegression(max_iter=200),
          "Decision Tree": DecisionTreeClassifier(),
          "KNN": KNeighborsClassifier(),
          "SVM": SVC(),
          "Naive Bayes": GaussianNB()}

accs = {}
for name, m in models.items():
    m.fit(X_train, y_train)
    acc = accuracy_score(y_test, m.predict(X_test))
    accs[name] = acc
    cv = cross_val_score(m, X, y, cv=5).mean()
    print(f"{name:20s} test acc = {acc:.3f}   5-fold CV = {cv:.3f}")

# Graph 1: accuracy comparison chart
plt.bar(accs.keys(), accs.values())
plt.ylim(0.8, 1.0); plt.ylabel("Accuracy"); plt.title("Algorithm comparison")
plt.xticks(rotation=20)
plt.show()

# Graph 2: confusion matrix of the best model
best = max(accs, key=accs.get)
ConfusionMatrixDisplay.from_estimator(models[best], X_test, y_test)
plt.title("Confusion matrix - " + best)
plt.show()
