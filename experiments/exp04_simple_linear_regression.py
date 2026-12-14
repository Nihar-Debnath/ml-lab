# pip install numpy scipy pandas matplotlib scikit-learn
import numpy as np
import matplotlib.pyplot as plt

x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 5, 4, 5])
m = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()  # slope
c = y.mean() - m * x.mean()                                                # intercept
print(f"y = {m:.2f}x + {c:.2f}")
print("Prediction for x=6:", m * 6 + c)

plt.scatter(x, y)
plt.plot(x, m * x + c, color="red")
plt.show()
