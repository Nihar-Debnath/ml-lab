# pip install numpy scipy pandas matplotlib scikit-learn
import statistics as st
import math
import numpy as np
from scipy import stats

data = [2, 4, 4, 4, 5, 5, 7, 9]
print("statistics -> mean:", st.mean(data), " median:", st.median(data))
print("math       -> sqrt(16):", math.sqrt(16), " pi:", round(math.pi, 3), " factorial(5):", math.factorial(5))
arr = np.array(data)
print("numpy      -> mean:", np.mean(arr), " std:", np.std(arr), " sum:", np.sum(arr))
print("numpy      -> 2x2 matrix product:\n", np.array([[1, 2], [3, 4]]) @ np.array([[5, 6], [7, 8]]))
print("scipy      -> mode:", stats.mode(arr, keepdims=False).mode, " skew:", stats.skew(arr))
print("scipy      -> t-test:", stats.ttest_1samp(arr, 5))
