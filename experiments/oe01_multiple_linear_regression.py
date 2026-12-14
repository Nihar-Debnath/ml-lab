# pip install numpy scipy pandas matplotlib scikit-learn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# features: area (sq ft), bedrooms, age of house (years)
X = np.array([[1000, 2, 10], [1500, 3, 5], [1200, 2, 8], [1800, 4, 3],
              [2000, 4, 2], [900, 2, 15], [1600, 3, 6], [2200, 5, 1]])
y = np.array([50, 75, 58, 95, 105, 42, 80, 120])   # price in lakhs

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1)
model = LinearRegression().fit(X_train, y_train)

print("Coefficients:", model.coef_)
print("Intercept   :", model.intercept_)
print("R2 score    :", model.score(X_test, y_test))
print("Price of 1700 sqft, 3 bed, 4 yrs old:", model.predict([[1700, 3, 4]])[0])

# Graph: actual vs predicted prices (points near the red line = good model)
pred = model.predict(X)
plt.scatter(y, pred)
plt.plot([y.min(), y.max()], [y.min(), y.max()], color="red")
plt.xlabel("Actual price"); plt.ylabel("Predicted price"); plt.title("Actual vs Predicted")
plt.show()
