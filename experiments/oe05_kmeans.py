# pip install numpy scipy pandas matplotlib scikit-learn
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans

X, _ = load_iris(return_X_y=True)
X = X[:, :2]                                   # use 2 features so it can be plotted

model = KMeans(n_clusters=3, n_init=10, random_state=1).fit(X)
print("Cluster centers:\n", model.cluster_centers_)

plt.scatter(X[:, 0], X[:, 1], c=model.labels_)
plt.scatter(*model.cluster_centers_.T, color="red", marker="x", s=100)
plt.show()
