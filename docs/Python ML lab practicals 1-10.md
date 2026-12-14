# Python ML lab practical guide

Dec 14, 2026 · @nihar

## Before you start

All ten programs ran successfully. None needs a data file or internet: the data is typed in or comes built into scikit-learn.

Install once, in Command Prompt:

```
pip install numpy pandas matplotlib scipy scikit-learn
```

- Save files as `q1.py`, `q2.py` and so on, then run with `python q1.py` or press F5 in IDLE. Google Colab also works, with nothing to install.
- Never name a file `math.py`, `statistics.py` or `pandas.py`. Python will import your file instead of the library and crash.
- Spaces at the start of a line matter. Indent the lines inside `for` by 4 spaces.
- Text prints first and the graph opens in a window. Close the window to end the program.

| Q | Topic | Graph |
| --- | --- | --- |
| 1 | Mean, median, mode, variance | Histogram |
| 2 | Basic libraries | None needed |
| 3 | Pandas and Matplotlib | Bar chart |
| 4 | Simple linear regression | Scatter plot + line |
| 5 | Multiple linear regression | Actual vs predicted |
| 6 | Decision tree | Tree diagram |
| 7 | KNN | Line graph |
| 8 | Logistic regression | Sigmoid curve |
| 9 | K-Means | Cluster scatter plot |
| 10 | Compare classifiers | Grouped bar chart |

## Q1. Central tendency and dispersion

```python
import statistics as st
import matplotlib.pyplot as plt

data = [10, 20, 20, 30, 40, 50, 60, 20, 30, 70]

mean = st.mean(data)
median = st.median(data)
print("Data:", data)
print("Mean:", mean)
print("Median:", median)
print("Mode:", st.mode(data))
print("Variance:", st.pvariance(data))
print("Standard Deviation:", round(st.pstdev(data), 2))

plt.hist(data, bins=7, edgecolor="black")
plt.axvline(mean, color="red", label="Mean")
plt.axvline(median, color="green", label="Median")
plt.title("Histogram of Data")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.legend()
plt.show()
```

Output:

```
Data: [10, 20, 20, 30, 40, 50, 60, 20, 30, 70]
Mean: 35
Median: 30.0
Mode: 20
Variance: 345
Standard Deviation: 18.57
```

Say this: mean is the average, median is the middle value, mode is the most frequent value. Variance and standard deviation show how spread out the data is. The histogram shows how often values occur. For sample variance, use `st.variance` and `st.stdev`.

## Q2. Statistics, Math, NumPy and SciPy

```python
import math
import statistics as st
import numpy as np
from scipy import stats

data = [2, 4, 4, 6, 8]
arr = np.array(data)

print("--- Math ---")
print("Square root of 16:", math.sqrt(16))
print("Factorial of 5:", math.factorial(5))

print("--- Statistics ---")
print("Mean:", st.mean(data))
print("Median:", st.median(data))

print("--- NumPy ---")
print("Array:", arr)
print("Array x 2:", arr * 2)
print("Sum:", arr.sum(), " Max:", arr.max(), " Min:", arr.min())

print("--- SciPy ---")
print("Mode:", stats.mode(arr).mode)
print("Skewness:", round(float(stats.skew(arr)), 3))
```

Output:

```
--- Math ---
Square root of 16: 4.0
Factorial of 5: 120
--- Statistics ---
Mean: 4.8
Median: 4
--- NumPy ---
Array: [2 4 4 6 8]
Array x 2: [ 4  8  8 12 16]
Sum: 24  Max: 8  Min: 2
--- SciPy ---
Mode: 4
Skewness: 0.272
```

Say this: Math works on single numbers, Statistics does basic statistics, NumPy does fast array operations, and SciPy does scientific calculations. No graph is needed.

## Q3. Pandas and Matplotlib

```python
import pandas as pd
import matplotlib.pyplot as plt

data = {"Name": ["Amit", "Riya", "John", "Sara", "Ravi"],
        "Marks": [75, 88, 62, 95, 70]}
df = pd.DataFrame(data)

print(df)
print("\nFirst 3 rows:")
print(df.head(3))
print("\nSummary:")
print(df.describe())
print("\nStudents with marks above 70:")
print(df[df["Marks"] > 70])

plt.bar(df["Name"], df["Marks"], color="skyblue")
plt.title("Student Marks")
plt.xlabel("Name")
plt.ylabel("Marks")
plt.show()
```

Output:

```
   Name  Marks
0  Amit     75
1  Riya     88
2  John     62
3  Sara     95
4  Ravi     70

First 3 rows:
   Name  Marks
0  Amit     75
1  Riya     88
2  John     62

Summary:
           Marks
count   5.000000
mean   78.000000
std    13.397761
min    62.000000
25%    70.000000
50%    75.000000
75%    88.000000
max    95.000000

Students with marks above 70:
   Name  Marks
0  Amit     75
1  Riya     88
3  Sara     95
```

Say this: Pandas stores data as a table called a DataFrame. Matplotlib draws graphs. A bar chart suits comparing marks across students.

## Q4. Simple linear regression

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

x = np.array([1, 2, 3, 4, 5, 6]).reshape(-1, 1)   # hours studied
y = np.array([35, 45, 50, 62, 70, 78])            # marks

model = LinearRegression()
model.fit(x, y)

print("Slope (m):", round(model.coef_[0], 2))
print("Intercept (c):", round(model.intercept_, 2))
print("Predicted marks for 7 hours:", round(model.predict([[7]])[0], 2))
print("R2 Score:", round(model.score(x, y), 4))

plt.scatter(x, y, color="blue", label="Actual data")
plt.plot(x, model.predict(x), color="red", label="Regression line")
plt.title("Simple Linear Regression")
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.legend()
plt.show()
```

Output:

```
Slope (m): 8.63
Intercept (c): 26.47
Predicted marks for 7 hours: 86.87
R2 Score: 0.9936
```

Say this: it fits the line y = mx + c using one input. The blue dots are real data and the red line is the prediction. An R2 near 1 means a good fit.

## Q5. Multiple linear regression (house price)

```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.DataFrame({
    "Area":     [800, 1000, 1200, 1500, 1800, 2000, 2200, 2500],
    "Bedrooms": [1, 2, 2, 3, 3, 3, 4, 4],
    "Age":      [15, 10, 12, 8, 5, 6, 3, 1],
    "Price":    [30, 42, 48, 65, 80, 85, 100, 118]})   # in lakhs

X = df[["Area", "Bedrooms", "Age"]]
y = df["Price"]

model = LinearRegression()
model.fit(X, y)
pred = model.predict(X)

print("Coefficients:", model.coef_.round(3))
print("Intercept:", round(model.intercept_, 2))
print("R2 Score:", round(r2_score(y, pred), 4))
print("Mean Absolute Error:", round(mean_absolute_error(y, pred), 2))

house = pd.DataFrame([[1600, 3, 7]], columns=X.columns)
print("Price of new house (lakhs):", round(model.predict(house)[0], 2))

plt.scatter(y, pred, color="blue", label="Houses")
plt.plot([30, 120], [30, 120], color="red", label="Perfect prediction")
plt.title("Actual vs Predicted House Price")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.legend()
plt.show()
```

Output:

```
Coefficients: [ 0.042 -0.656 -1.261]
Intercept: 14.4
R2 Score: 0.996
Mean Absolute Error: 1.25
Price of new house (lakhs): 70.42
```

Say this: several inputs (area, bedrooms, age) predict one output (price). Dots close to the red line mean accurate predictions. Scores here are measured on the training data itself.

## Q6. Decision tree with parameter tuning

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=42)

# Parameter tuning: try all combinations and pick the best
params = {"max_depth": [2, 3, 4, 5],
          "criterion": ["gini", "entropy"],
          "min_samples_split": [2, 5, 10]}
grid = GridSearchCV(DecisionTreeClassifier(random_state=42), params, cv=5)
grid.fit(X_train, y_train)

best = grid.best_estimator_
pred = best.predict(X_test)
print("Best Parameters:", grid.best_params_)
print("Best CV Score:", round(grid.best_score_, 4))
print("Test Accuracy:", round(accuracy_score(y_test, pred), 4))

plt.figure(figsize=(10, 6))
plot_tree(best, feature_names=iris.feature_names,
          class_names=list(iris.target_names), filled=True)
plt.title("Best Decision Tree")
plt.show()
```

Output:

```
Best Parameters: {'criterion': 'gini', 'max_depth': 4, 'min_samples_split': 10}
Best CV Score: 0.9429
Test Accuracy: 1.0
```

Say this: the tree asks yes/no questions to classify flowers. GridSearchCV tries every parameter combination with 5-fold cross-validation and keeps the best.

## Q7. K-Nearest Neighbors

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=2)

k_values = range(1, 16)
scores = []
for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    scores.append(model.score(X_test, y_test))

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("Accuracy (K=5):", round(accuracy_score(y_test, pred), 4))
print("Confusion Matrix:")
print(confusion_matrix(y_test, pred))
new = model.predict([[5.1, 3.5, 1.4, 0.2]])
print("Predicted flower:", iris.target_names[new[0]])

plt.plot(k_values, scores, marker="o")
plt.title("K Value vs Accuracy")
plt.xlabel("K")
plt.ylabel("Accuracy")
plt.show()
```

Output:

```
Accuracy (K=5): 1.0
Confusion Matrix:
[[17  0  0]
 [ 0 15  0]
 [ 0  0 13]]
Predicted flower: setosa
```

Say this: KNN looks at the K closest points and takes a majority vote. The diagonal of the confusion matrix counts correct predictions. The graph shows accuracy for each K.

## Q8. Logistic regression

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)  # hours
y = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 1])                  # 0=Fail, 1=Pass

model = LogisticRegression()
model.fit(X, y)
pred = model.predict(X)

print("Predictions:", pred)
print("Accuracy:", accuracy_score(y, pred))
print("Confusion Matrix:")
print(confusion_matrix(y, pred))
print("Result for 6.5 hours (1=Pass):", model.predict([[6.5]])[0])
print("Probability of passing:", round(model.predict_proba([[6.5]])[0][1], 3))

x_line = np.linspace(0, 11, 100).reshape(-1, 1)
plt.scatter(X, y, color="blue", label="Actual data")
plt.plot(x_line, model.predict_proba(x_line)[:, 1], color="red", label="Sigmoid curve")
plt.title("Logistic Regression")
plt.xlabel("Hours Studied")
plt.ylabel("Probability of Passing")
plt.legend()
plt.show()
```

Output:

```
Predictions: [0 0 0 0 0 1 1 1 1 1]
Accuracy: 0.8
Confusion Matrix:
[[4 1]
 [1 4]]
Result for 6.5 hours (1=Pass): 1
Probability of passing: 0.712
```

Say this: despite its name, it is used for classification. The S-shaped sigmoid curve gives a probability, and 0.5 or more means Pass.

## Q9. K-Means clustering

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

X = np.array([[1, 2], [2, 1], [1, 1], [2, 3],
              [8, 8], [9, 9], [8, 10], [10, 8],
              [1, 9], [2, 10], [3, 9], [2, 8]])

model = KMeans(n_clusters=3, n_init=10, random_state=42)
labels = model.fit_predict(X)
centers = model.cluster_centers_

print("Cluster labels:", labels)
print("Cluster centers:")
print(centers)
print("Inertia:", round(model.inertia_, 2))
print("New point [9, 7] belongs to cluster:", model.predict([[9, 7]])[0])

plt.scatter(X[:, 0], X[:, 1], c=labels, s=60)
plt.scatter(centers[:, 0], centers[:, 1], c="red", marker="X", s=200, label="Centroids")
plt.title("K-Means Clustering")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend(loc="center")
plt.show()
```

Output:

```
Cluster labels: [1 1 1 1 0 0 0 0 2 2 2 2]
Cluster centers:
[[8.75 8.75]
 [1.5  1.75]
 [2.   9.  ]]
Inertia: 13.25
New point [9, 7] belongs to cluster: 0
```

Say this: K-Means is unsupervised, so there are no answers given. It groups nearby points around 3 centroids (red crosses). Inertia is the total squared distance to the centroids.

## Q10. Performance analysis of classifiers

```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, random_state=42)

scaler = StandardScaler()                 # brings all columns to same scale
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

models = {"Logistic": LogisticRegression(),
          "Decision Tree": DecisionTreeClassifier(random_state=42),
          "KNN": KNeighborsClassifier(),
          "Naive Bayes": GaussianNB()}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    p = model.predict(X_test)
    results[name] = [accuracy_score(y_test, p), precision_score(y_test, p),
                     recall_score(y_test, p), f1_score(y_test, p)]

table = pd.DataFrame(results, index=["Accuracy", "Precision", "Recall", "F1"]).T
print(table.round(4))
print("Best model:", table["Accuracy"].idxmax())

table.plot(kind="bar", figsize=(9, 5))
plt.title("Performance of Classification Algorithms")
plt.ylabel("Score")
plt.ylim(0.8, 1.0)
plt.xticks(rotation=0)
plt.legend(loc="upper right", ncol=4)
plt.tight_layout()
plt.show()
```

Output:

```
               Accuracy  Precision  Recall      F1
Logistic         0.9825     0.9907  0.9815  0.9860
Decision Tree    0.9415     0.9712  0.9352  0.9528
KNN              0.9591     0.9633  0.9722  0.9677
Naive Bayes      0.9357     0.9450  0.9537  0.9493
Best model: Logistic
```

Say this: four algorithms are tested on the same breast cancer data. Logistic regression scores highest. The y-axis starts at 0.8 so the differences are visible.

## Last-minute revision

Most model programs (Q4 to Q10) follow the same five steps, so learn these first:

1. Import the libraries.
2. Prepare the data (X = inputs, y = answer).
3. Create the model, for example `model = LinearRegression()`.
4. Train with `model.fit(X, y)`, then use `model.predict(...)`. K-Means needs only X.
5. Print the results and draw the graph.

If you get an error, read the last line first. `ModuleNotFoundError` means run the pip command. `NameError` usually means a spelling or capital letter mistake. `IndentationError` means wrong spaces.

Tonight, type and run Q1, Q4 and Q7 yourself without copying and pasting. A different library version may change the decimals or the cluster numbers slightly.
