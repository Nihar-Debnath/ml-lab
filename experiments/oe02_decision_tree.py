# pip install numpy scipy pandas matplotlib scikit-learn
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

params = {"max_depth": [1, 2, 3, 4, 5], "criterion": ["gini", "entropy"], "min_samples_split": [2, 5, 10]}
grid = GridSearchCV(DecisionTreeClassifier(random_state=1), params, cv=5)
grid.fit(X_train, y_train)

print("Best parameters:", grid.best_params_)
print("Test accuracy  :", accuracy_score(y_test, grid.predict(X_test)))

# Graph: the tuned decision tree
plot_tree(grid.best_estimator_, filled=True, feature_names=load_iris().feature_names,
          class_names=load_iris().target_names)
plt.show()
