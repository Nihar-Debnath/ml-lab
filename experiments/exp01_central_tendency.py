# pip install numpy scipy pandas matplotlib scikit-learn
import statistics as st

data = [4, 8, 6, 5, 3, 8, 9, 5, 8]
print("Mean     :", st.mean(data))
print("Median   :", st.median(data))
print("Mode     :", st.mode(data))
print("Variance :", st.variance(data))   # sample variance
print("Std Dev  :", st.stdev(data))      # sample std deviation
