import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# load dataset
df = pd.read_csv("titanic.csv")

print(df.head())
print(df.describe())

# Age distribution
sns.histplot(df["Age"])
plt.title("Age Distribution")
plt.show()

# Survival by gender
sns.countplot(x="Sex", hue="Survived", data=df)
plt.title("Survival by Gender")
plt.show()

# Fare vs class
sns.boxplot(x="Pclass", y="Fare", data=df)
plt.title("Fare by Class")
plt.show()

# Correlation heatmap
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Heatmap")
plt.show()