# Machine learning practical exam: all 9 programs

Complete, tested Python programs with copy buttons, the exact output each one printed when run, and the graph it draws. The examiner picks one, so each program stands on its own.

[1 Multiple Linear Regression](#mlr) [2 Decision Tree](#dt) [3 K-Nearest Neighbors](#knn) [4 Logistic Regression](#logreg) [5 K-Means Clustering](#kmeans) [6 Performance Analysis](#perf) [7 Support Vector Machine](#svm) [8 Hidden Markov Model](#hmm) [9 Linear Discriminant Analysis](#lda)

## Before the exam

### 1. Install the libraries (once)

pip install numpy pandas matplotlib scikit-learn

If you use Jupyter Notebook as well: pip install notebook

### 2. Run a program

- **Jupyter Notebook:** paste the program into one cell and press Shift+Enter. The graph appears below the output.
- **VS Code, IDLE or Spyder:** paste, save as a .py file and run. The graph opens in a separate window. **Close that window** so the program can finish.
- **Command line:** python myfile.py

### 3. Things that save marks

- Every program is self-contained: imports, data, model, output and graph are all in one file.
- Lines starting with # are comments that explain each step. Read them so you can explain the code to the examiner.
- Programs 5 and 6 draw two graphs side by side in one window. All other programs draw one graph.
- Your numbers should match the outputs below. A tiny difference is possible on a different library version.

Never name your file the same as a library (for example sklearn.py, random.py or numpy.py). Python will import your file instead of the library and show a confusing error.

Tested with scikit-learn 1.9, NumPy 2.5, Pandas 3.0 and Matplotlib 3.11. The code uses only basic features, so recent older versions (scikit-learn 1.0 or later) also work.

1

## Multiple Linear Regression

House price prediction

Predicts a number (house price) from several inputs (area, bedrooms, age). The model learns a formula: price = intercept + a×area + b×bedrooms + c×age.

### Complete program

```python
# Multiple Linear Regression - House Price Prediction
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Sample data: area (sq ft), bedrooms, age (years) -> price (in lakhs)
data = pd.DataFrame({
    'area':     [850, 900, 1000, 1100, 1250, 1400, 1500, 1650, 1800, 2000, 2200, 2400],
    'bedrooms': [2,   2,   2,    3,    3,    3,    3,    4,    4,    4,    5,    5],
    'age':      [5,   20,  12,   3,    15,   8,    25,   6,    18,   10,   4,    12],
    'price':    [58,  52,  60,   76,   74,   88,   83,   105,  104,  120,  138,  144]})

# 2. Split into inputs (X) and output (y), then into train and test sets
X = data[['area', 'bedrooms', 'age']]
y = data['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1)

# 3. Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Predict on test data and measure performance
y_pred = model.predict(X_test)
print("Intercept:", round(model.intercept_, 2))
print("Coefficients (area, bedrooms, age):", model.coef_.round(3))
print("R2 Score :", round(r2_score(y_test, y_pred), 3))
print("MSE      :", round(mean_squared_error(y_test, y_pred), 3))

# 5. Predict price of a new house
new_house = pd.DataFrame({'area': [1300], 'bedrooms': [3], 'age': [7]})
print("Predicted price of new house (1300 sqft, 3 BHK, 7 yrs): Rs.",
      round(model.predict(new_house)[0], 2), "lakhs")

# 6. Graph: actual vs predicted prices
plt.scatter(y_test, y_pred, color='blue', label='Test houses')
plt.plot([y.min(), y.max()], [y.min(), y.max()], color='red', label='Perfect prediction')
plt.xlabel('Actual Price (lakhs)')
plt.ylabel('Predicted Price (lakhs)')
plt.title('Actual vs Predicted House Prices')
plt.legend()
plt.show()
```

### Expected output

```
Intercept: 11.35
Coefficients (area, bedrooms, age): [ 0.053  2.62  -0.62 ]
R2 Score : 0.958
MSE      : 2.118
Predicted price of new house (1300 sqft, 3 BHK, 7 yrs): Rs. 83.23 lakhs
```

- **Intercept and Coefficients** are the learned formula. Each extra sq ft adds about 0.053 lakh, each bedroom adds about 2.6 lakh, and each year of age lowers the price by about 0.62 lakh.
- **R2 Score** close to 1 means a good fit (0.958 here). **MSE** is the average squared error, so smaller is better.
- The last line predicts the price of a brand-new house.

### Graph produced

Graph produced by program 1

Actual vs Predicted scatter plot. Each blue dot is a test house. The red line is perfect prediction, so dots close to the line mean accurate predictions.

### If the examiner asks

- Multiple linear regression has one output and two or more inputs.
- train_test_split keeps some data hidden so we can test the model on houses it has never seen.
- R2 tells how much of the price variation the model explains.

2

## Decision Tree with Parameter Tuning

GridSearchCV on the Iris dataset

A decision tree classifies flowers by asking a chain of yes/no questions. Parameter tuning tries many settings (max_depth, criterion, min_samples_split) and keeps the best one using GridSearchCV.

### Complete program

```python
# Decision Tree with Parameter Tuning (GridSearchCV)
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

# 1. Load data and split
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.3, random_state=1)

# 2. Tree with default parameters
default_tree = DecisionTreeClassifier(random_state=1)
default_tree.fit(X_train, y_train)
print("Accuracy before tuning:", round(accuracy_score(y_test, default_tree.predict(X_test)), 3))

# 3. Parameter tuning: try many combinations and pick the best
params = {'max_depth': [1, 2, 3, 4, 5],
          'criterion': ['gini', 'entropy'],
          'min_samples_split': [2, 5, 10]}
grid = GridSearchCV(DecisionTreeClassifier(random_state=1), params, cv=5)
grid.fit(X_train, y_train)
print("Best parameters       :", grid.best_params_)
print("Best cross-val score  :", round(grid.best_score_, 3))

# 4. Test the best tree
best_tree = grid.best_estimator_
print("Accuracy after tuning :", round(accuracy_score(y_test, best_tree.predict(X_test)), 3))

# 5. Graph: draw the tuned decision tree
plt.figure(figsize=(12, 7))
plot_tree(best_tree, feature_names=iris.feature_names, class_names=iris.target_names, filled=True)
plt.title('Tuned Decision Tree')
plt.show()
```

### Expected output

```
Accuracy before tuning: 0.956
Best parameters       : {'criterion': 'gini', 'max_depth': 3, 'min_samples_split': 2}
Best cross-val score  : 0.952
Accuracy after tuning : 0.956
```

- **Accuracy before tuning** is the default tree on the test data.
- **Best parameters** is the winning combination found by the grid search. **Best cross-val score** is its average score over 5 folds of the training data.
- **Accuracy after tuning** is the tuned tree on the test data. It is the same here because Iris is an easy dataset. On harder data tuning usually helps and reduces overfitting.

### Graph produced

Graph produced by program 2

The tuned tree itself. Each box shows the question asked, the gini value (impurity, 0 means pure), the number of samples, the count of each class, and the predicted class. Box colour shows the class, and darker means purer.

### If the examiner asks

- gini and entropy are two ways to measure how mixed a node is.
- max_depth limits tree height. A very deep tree overfits.
- A leaf node is a box with no further question. It gives the final answer.

3

## K-Nearest Neighbors (KNN)

Choosing the best K on the Iris dataset

KNN classifies a new point by looking at its K closest training points and taking a majority vote. The program tries K = 1 to 15 and picks the best.

### Complete program

```python
# K-Nearest Neighbors (KNN)
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Load data and split
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.3, random_state=5)

# 2. Try different values of K and store the accuracy of each
k_values = range(1, 16)
accuracies = []
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    accuracies.append(accuracy_score(y_test, knn.predict(X_test)))

# 3. Choose the best K
best_k = k_values[accuracies.index(max(accuracies))]
print("Best K        :", best_k)
print("Best Accuracy :", round(max(accuracies), 3))

# 4. Train final model with best K and predict a new flower
knn = KNeighborsClassifier(n_neighbors=best_k)
knn.fit(X_train, y_train)
print("Confusion Matrix:\n", confusion_matrix(y_test, knn.predict(X_test)))
new_flower = [[5.1, 3.5, 1.4, 0.2]]
print("Prediction for [5.1, 3.5, 1.4, 0.2] :", iris.target_names[knn.predict(new_flower)[0]])

# 5. Graph: accuracy for each K
plt.plot(k_values, accuracies, marker='o', color='green')
plt.xlabel('K (number of neighbors)')
plt.ylabel('Accuracy')
plt.title('KNN: Accuracy vs K')
plt.grid(True)
plt.show()
```

### Expected output

```
Best K        : 8
Best Accuracy : 1.0
Confusion Matrix:
 [[15  0  0]
 [ 0 16  0]
 [ 0  0 14]]
Prediction for [5.1, 3.5, 1.4, 0.2] : setosa
```

- **Best K** and **Best Accuracy** come from the loop over K values.
- **Confusion Matrix**: rows are actual classes, columns are predicted classes. Numbers on the diagonal are correct predictions, and all other numbers are mistakes.
- The last line classifies a new flower with measurements \[5.1, 3.5, 1.4, 0.2\] as setosa.

### Graph produced

Graph produced by program 3

Line graph of accuracy against K. It shows how the choice of K changes performance, and the highest point is the best K.

### If the examiner asks

- KNN is a lazy learner. It does no training and only stores the data.
- Very small K can overfit and very large K can underfit.
- It uses Euclidean distance by default.

4

## Logistic Regression

Pass or fail from hours studied

Despite its name it is a classification algorithm. It outputs a probability between 0 and 1 using an S-shaped (sigmoid) curve, and predicts class 1 when the probability is above 0.5.

### Complete program

```python
# Logistic Regression: Will a student pass (1) or fail (0) based on study hours?
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Sample data
hours  = np.array([0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10])
passed = np.array([0,   0, 0,   0, 0,   0, 1,   0, 1,   0, 1,   1, 1,   1, 1,   1, 1,   1, 1,   1])
X = hours.reshape(-1, 1)      # sklearn needs 2D input

# 2. Split, train
X_train, X_test, y_train, y_test = train_test_split(X, passed, test_size=0.25, random_state=2)
model = LogisticRegression()
model.fit(X_train, y_train)

# 3. Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# 4. Predict for new students
for h in [2, 5, 8]:
    result = "PASS" if model.predict([[h]])[0] == 1 else "FAIL"
    prob = model.predict_proba([[h]])[0][1]
    print(f"Study hours = {h}: {result}  (probability of passing = {prob:.2f})")

# 5. Graph: data points and the S-shaped (sigmoid) curve
x_line = np.linspace(0, 10, 100).reshape(-1, 1)
plt.scatter(hours, passed, color='blue', label='Students (0=Fail, 1=Pass)')
plt.plot(x_line, model.predict_proba(x_line)[:, 1], color='red', label='Probability of passing')
plt.xlabel('Hours Studied')
plt.ylabel('Probability / Result')
plt.title('Logistic Regression Curve')
plt.legend()
plt.show()
```

### Expected output

```
Accuracy: 0.8
Confusion Matrix:
 [[2 1]
 [0 2]]
              precision    recall  f1-score   support

           0       1.00      0.67      0.80         3
           1       0.67      1.00      0.80         2

    accuracy                           0.80         5
   macro avg       0.83      0.83      0.80         5
weighted avg       0.87      0.80      0.80         5

Study hours = 2: FAIL  (probability of passing = 0.12)
Study hours = 5: PASS  (probability of passing = 0.81)
Study hours = 8: PASS  (probability of passing = 0.99)
```

- **Accuracy** and the **Confusion Matrix** \[2 1\],\[0 2\] mean: 2 fails predicted correctly, 1 fail wrongly predicted as pass, 0 passes missed, 2 passes predicted correctly.
- **Classification report** gives precision, recall and F1-score for each class.
- The last three lines predict for students who study 2, 5 and 8 hours, with the probability of passing.

### Graph produced

Graph produced by program 4

Blue dots are the real students (0 = fail, 1 = pass). The red S-curve is the predicted probability of passing as study hours increase.

### If the examiner asks

- The sigmoid function squeezes any number into the range 0 to 1.
- Linear regression predicts a number. Logistic regression predicts a class.
- The default threshold is 0.5.

5

## K-Means Clustering

Elbow method and 3 clusters

K-Means is unsupervised, so there are no labels. It splits the data into K groups by repeatedly moving K centre points (centroids) to the middle of their nearest points.

### Complete program

```python
# K-Means Clustering
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# 1. Create sample data with 3 natural groups
X, _ = make_blobs(n_samples=200, centers=3, cluster_std=1.0, random_state=4)

# 2. Elbow method: find the best number of clusters
wcss = []
for k in range(1, 9):
    wcss.append(KMeans(n_clusters=k, n_init=10, random_state=1).fit(X).inertia_)

# 3. Apply K-Means with K = 3
kmeans = KMeans(n_clusters=3, n_init=10, random_state=1)
labels = kmeans.fit_predict(X)
print("Cluster centres:\n", kmeans.cluster_centers_.round(2))
print("Points in each cluster:", [int((labels == i).sum()) for i in range(3)])
print("WCSS (inertia):", round(kmeans.inertia_, 2))

# 4. Graphs
plt.figure(figsize=(11, 4))

plt.subplot(1, 2, 1)                       # Left graph: elbow curve
plt.plot(range(1, 9), wcss, marker='o')
plt.xlabel('Number of clusters (K)')
plt.ylabel('WCSS')
plt.title('Elbow Method')

plt.subplot(1, 2, 2)                       # Right graph: clusters
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            color='red', marker='X', s=200, label='Centroids')
plt.title('K-Means Clusters (K=3)')
plt.legend()
plt.show()
```

### Expected output

```
Cluster centres:
 [[ 9.55  0.94]
 [ 4.09 -5.49]
 [ 9.45  4.34]]
Points in each cluster: [68, 66, 66]
WCSS (inertia): 375.05
```

- **Cluster centres** are the (x, y) position of each centroid.
- **Points in each cluster** shows the group sizes. They add up to 200.
- **WCSS (inertia)** is the total squared distance of points from their centroid. Smaller means tighter clusters.
- The numbering of clusters (0, 1, 2) can come out in a different order when you run it, but the groups are the same.

### Graph produced

Graph produced by program 5

Left: the Elbow curve. WCSS drops sharply until K = 3 and then flattens, so K = 3 is the best choice. Right: the 200 points coloured by cluster, with a red X marking each centroid.

### If the examiner asks

- Elbow method means choosing K where the WCSS curve bends.
- A centroid is the mean position of a cluster.
- K-Means needs K to be chosen in advance.

6

## Performance Analysis of Classification Algorithms

Six algorithms on the Breast Cancer dataset

Trains six classifiers on the same data and compares Accuracy, Precision, Recall and F1-score in one table, then draws a bar graph and the confusion matrix of the best one.

### Complete program

```python
# Performance analysis of classification algorithms (Breast Cancer dataset)
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay

# 1. Load data, split, and scale
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.3, random_state=1)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 2. List of algorithms to compare
models = {'Logistic Regression': LogisticRegression(max_iter=1000),
          'Decision Tree': DecisionTreeClassifier(random_state=1),
          'KNN': KNeighborsClassifier(),
          'SVM': SVC(),
          'Naive Bayes': GaussianNB(),
          'Random Forest': RandomForestClassifier(random_state=1)}

# 3. Train each model and store its scores
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results.append([name, accuracy_score(y_test, pred), precision_score(y_test, pred),
                    recall_score(y_test, pred), f1_score(y_test, pred)])
table = pd.DataFrame(results, columns=['Algorithm', 'Accuracy', 'Precision', 'Recall', 'F1-Score']).round(3)
print(table.to_string(index=False))

# 4. Find the best algorithm
best = table.loc[table['Accuracy'].idxmax(), 'Algorithm']
print("\nBest algorithm based on accuracy:", best)

# 5. Graphs
plt.figure(figsize=(14, 5.5))

plt.subplot(1, 2, 1)                       # Left: bar graph comparing algorithms
table.plot(x='Algorithm', y=['Accuracy', 'Precision', 'Recall', 'F1-Score'], kind='bar', ax=plt.gca())
plt.ylim(0.85, 1.05)
plt.legend(loc='upper center', ncol=4, fontsize=8)
plt.title('Algorithm Comparison')
plt.xticks(rotation=30)

plt.subplot(1, 2, 2)                       # Right: confusion matrix of best algorithm
ConfusionMatrixDisplay.from_estimator(models[best], X_test, y_test, display_labels=data.target_names, ax=plt.gca())
plt.title('Confusion Matrix: ' + best)
plt.tight_layout()
plt.show()
```

### Expected output

```
          Algorithm  Accuracy  Precision  Recall  F1-Score
Logistic Regression     0.971      0.981   0.972     0.977
      Decision Tree     0.930      0.900   1.000     0.947
                KNN     0.959      0.947   0.991     0.968
                SVM     0.971      0.972   0.981     0.977
        Naive Bayes     0.936      0.953   0.944     0.949
      Random Forest     0.947      0.946   0.972     0.959

Best algorithm based on accuracy: Logistic Regression
```

- **Accuracy**: share of all predictions that are correct. **Precision**: of those predicted benign, how many really are. **Recall**: of all real benign cases, how many were found. **F1**: balance of precision and recall.
- Logistic Regression and SVM tie at 0.971. The program prints the first one with the highest accuracy.
- StandardScaler puts all features on the same scale, which helps KNN, SVM and Logistic Regression.

### Graph produced

Graph produced by program 6

Left: grouped bar graph with four bars (the four metrics) per algorithm, so you can compare them at a glance. Right: confusion matrix of the best algorithm, where the yellow and teal boxes on the diagonal are the correct predictions.

### If the examiner asks

- Recall matters most when missing a positive case is costly, as with cancer.
- Accuracy alone can mislead when the classes are unbalanced.
- A confusion matrix shows true/false positives and negatives.

7

## Support Vector Machine (SVM)

Linear SVM on sample data

SVM draws the line that separates two classes with the widest possible margin. The points closest to the line are called support vectors.

### Complete program

```python
# Support Vector Machine (SVM) on sample data
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Create sample data: 2 classes, 2 features (so we can draw it)
X, y = make_blobs(n_samples=100, centers=2, cluster_std=1.5, random_state=6)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

# 2. Train a linear SVM
model = SVC(kernel='linear')
model.fit(X_train, y_train)

# 3. Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Number of support vectors:", len(model.support_vectors_))
print("Prediction for point [2, 3]:", model.predict([[2, 3]])[0])

# 4. Try other kernels
for k in ['linear', 'poly', 'rbf']:
    acc = SVC(kernel=k).fit(X_train, y_train).score(X_test, y_test)
    print("Kernel", k, "-> Accuracy:", round(acc, 3))

# 5. Graph: data, decision boundary and support vectors
xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 200),
                     np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 200))
Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
plt.contourf(xx, yy, Z, alpha=0.25, cmap='coolwarm')           # coloured regions
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolors='k')
plt.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1],
            s=150, facecolors='none', edgecolors='black', label='Support vectors')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('SVM Decision Boundary (Linear Kernel)')
plt.legend()
plt.show()
```

### Expected output

```
Accuracy: 0.967
Confusion Matrix:
 [[15  0]
 [ 1 14]]
Number of support vectors: 3
Prediction for point [2, 3]: 0
Kernel linear -> Accuracy: 0.967
Kernel poly -> Accuracy: 0.967
Kernel rbf -> Accuracy: 1.0
```

- **Accuracy** and **Confusion Matrix** on the test data.
- **Number of support vectors** is how many points define the boundary.
- **Kernel loop** compares linear, poly and rbf kernels. A kernel decides the shape of the boundary (straight line or curved).
- The sample data is random, but random_state keeps it the same on every run.

### Graph produced

Graph produced by program 7

Background colours show the two regions the SVM has learned. Dots are the data points, and the black circles are the support vectors. The boundary between the two colours is the decision line.

### If the examiner asks

- Support vectors are the closest points to the boundary.
- The margin is the gap between the boundary and the support vectors.
- The rbf kernel can separate data that a straight line cannot.

8

## Hidden Markov Model (HMM)

Weather (hidden) and daily activity (observed)

In an HMM the real state (Rainy or Sunny) is hidden, and we only see what it causes (Walk, Shop, Clean). The program uses three tables: start probabilities, transition probabilities and emission probabilities. It is written with NumPy only, so nothing extra needs installing.

### Complete program

```python
# Hidden Markov Model (using only NumPy - no extra installation needed)
# Hidden states : Rainy, Sunny (cannot be seen directly)
# Observations  : Walk, Shop, Clean (what we can see)
import numpy as np
import matplotlib.pyplot as plt

states = ['Rainy', 'Sunny']
observations = ['Walk', 'Shop', 'Clean']

start_prob = np.array([0.6, 0.4])                 # P(first day is Rainy / Sunny)
trans_prob = np.array([[0.7, 0.3],                # Rainy -> Rainy, Sunny
                       [0.4, 0.6]])               # Sunny -> Rainy, Sunny
emit_prob = np.array([[0.1, 0.4, 0.5],            # Rainy -> Walk, Shop, Clean
                      [0.6, 0.3, 0.1]])           # Sunny -> Walk, Shop, Clean

# Observed sequence (0=Walk, 1=Shop, 2=Clean)
obs = [0, 1, 2, 0, 0]
print("Observed activities:", [observations[o] for o in obs])
T = len(obs)

# ---------- Forward algorithm: probability of the observed sequence ----------
alpha = np.zeros((T, 2))
alpha[0] = start_prob * emit_prob[:, obs[0]]
for t in range(1, T):
    for j in range(2):
        alpha[t, j] = np.sum(alpha[t - 1] * trans_prob[:, j]) * emit_prob[j, obs[t]]
print("Probability of this sequence (Forward):", round(alpha[-1].sum(), 6))

# ---------- Viterbi algorithm: most likely hidden weather ----------
delta = np.zeros((T, 2))
path = np.zeros((T, 2), dtype=int)
delta[0] = start_prob * emit_prob[:, obs[0]]
for t in range(1, T):
    for j in range(2):
        scores = delta[t - 1] * trans_prob[:, j]
        path[t, j] = np.argmax(scores)
        delta[t, j] = np.max(scores) * emit_prob[j, obs[t]]

best = [int(np.argmax(delta[-1]))]                # go backwards to get the best path
for t in range(T - 1, 0, -1):
    best.insert(0, int(path[t, best[0]]))
print("Most likely weather (Viterbi):", [states[s] for s in best])
print("Probability of this best path:", round(delta[-1].max(), 6))

# ---------- Graph: hidden states found by Viterbi ----------
plt.step(range(1, T + 1), best, where='mid', marker='o', color='purple')
plt.yticks([0, 1], states)
plt.xticks(range(1, T + 1), [observations[o] for o in obs])
plt.xlabel('Observed activity on each day')
plt.ylabel('Hidden weather')
plt.title('HMM: Most Likely Weather Sequence (Viterbi)')
plt.grid(True)
plt.show()
```

### Expected output

```
Observed activities: ['Walk', 'Shop', 'Clean', 'Walk', 'Walk']
Probability of this sequence (Forward): 0.003303
Most likely weather (Viterbi): ['Sunny', 'Rainy', 'Rainy', 'Sunny', 'Sunny']
Probability of this best path: 0.000871
```

- **Forward algorithm** gives the probability of seeing this exact sequence of activities (0.003303).
- **Viterbi algorithm** finds the most likely hidden weather for each day, and the probability of that best path.
- Reading the result: Walk is likely on a sunny day, and Shop and Clean are likely on rainy days, so the model infers Sunny, Rainy, Rainy, Sunny, Sunny.

### Graph produced

Graph produced by program 8

A step graph of the hidden weather chosen by Viterbi. The x-axis shows the activity observed each day, and the line jumps between Sunny and Rainy.

### If the examiner asks

- An HMM has 3 parameters: start probabilities, transition matrix and emission matrix.
- Forward algorithm = evaluation. Viterbi = decoding. Baum-Welch = learning.
- If your lab machine has the hmmlearn library (pip install hmmlearn), the examiner may accept it, but this NumPy version needs no extra install.

9

## Linear Discriminant Analysis (LDA)

Classification and dimension reduction on Iris

LDA is supervised. It finds new axes that separate the classes as much as possible. It can be used as a classifier, and also to squeeze 4 features down to 2 for plotting.

### Complete program

```python
# Linear Discriminant Analysis (LDA)
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Load data and split
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.3, random_state=1)

# 2. Train LDA and test it as a classifier
lda = LinearDiscriminantAnalysis()
lda.fit(X_train, y_train)
y_pred = lda.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Explained variance ratio:", lda.explained_variance_ratio_.round(3))
print("Prediction for [6.0, 3.0, 4.8, 1.8]:", iris.target_names[lda.predict([[6.0, 3.0, 4.8, 1.8]])[0]])

# 3. Use LDA to reduce 4 features to 2 features
X_2d = LinearDiscriminantAnalysis(n_components=2).fit_transform(iris.data, iris.target)

# 4. Graph: all flowers plotted using the 2 new LDA features
for i, name in enumerate(iris.target_names):
    plt.scatter(X_2d[iris.target == i, 0], X_2d[iris.target == i, 1], label=name)
plt.xlabel('LD1')
plt.ylabel('LD2')
plt.title('LDA: Iris Data Reduced to 2 Dimensions')
plt.legend(loc='center', bbox_to_anchor=(0.68, 0.5))
plt.show()
```

### Expected output

```
Accuracy: 1.0
Confusion Matrix:
 [[14  0  0]
 [ 0 18  0]
 [ 0  0 13]]
Explained variance ratio: [0.99 0.01]
Prediction for [6.0, 3.0, 4.8, 1.8]: virginica
```

- **Accuracy** and **Confusion Matrix** show how well LDA classifies the test flowers.
- **Explained variance ratio** \[0.99 0.01\] means the first new axis (LD1) carries 99% of the class separation.
- The last line classifies a new flower as virginica.

### Graph produced

Graph produced by program 9

All 150 flowers drawn using the two LDA axes (LD1 and LD2). Setosa (blue) is far away from the others, while versicolor and virginica are close but still mostly separated.

### If the examiner asks

- LDA uses the class labels (supervised). PCA does not (unsupervised).
- LDA maximises distance between classes and minimises spread inside each class.
- For 3 classes LDA gives at most 2 axes.

Every program above was executed before this page was made. The outputs and graphs are the real results.