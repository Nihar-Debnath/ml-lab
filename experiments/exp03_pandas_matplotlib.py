# pip install numpy scipy pandas matplotlib scikit-learn
import pandas as pd
import matplotlib.pyplot as plt

df = pd.DataFrame({"Name": ["A", "B", "C", "D"],
                   "Marks": [80, 65, 90, 72],
                   "Age": [20, 21, 20, 22]})
print(df)
print(df.describe())
print("Average marks:", df["Marks"].mean())
print(df[df["Marks"] > 70])           # filtering rows

plt.bar(df["Name"], df["Marks"])      # bar chart
plt.xlabel("Student"); plt.ylabel("Marks"); plt.title("Marks")
plt.show()
plt.plot(df["Name"], df["Marks"], marker="o")  # line chart
plt.show()
