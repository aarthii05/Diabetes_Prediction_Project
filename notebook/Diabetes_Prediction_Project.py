# Databricks notebook source
from pyspark.sql import SparkSession

# Create or get the existing Spark session
spark = SparkSession.builder.getOrCreate()
print("Spark version:", spark.version)


# COMMAND ----------

# Read the diabetes table created during upload
df = spark.table("diabetes")

# Display first few rows
display(df)

# Show column info
df.printSchema()


# COMMAND ----------

from pyspark.sql.functions import col, when, count

# Check for missing values in each column
df.select([count(when(col(c).isNull(), c)).alias(c) for c in df.columns]).show()


# COMMAND ----------

# Check column types
df.dtypes


# COMMAND ----------

from pyspark.sql.functions import mean

for c in df.columns:
    if dict(df.dtypes)[c] in ['int', 'double']:
        mean_val = df.select(mean(col(c))).collect()[0][0]
        df = df.na.fill({c: mean_val})


# COMMAND ----------

# Show summary statistics
df.describe().show()


# COMMAND ----------

# Count of 0 vs 1 in Outcome
df.groupBy("Outcome").count().show()


# COMMAND ----------

# Example: Histogram for Glucose
display(df.select("Glucose"))

# Example: Scatter plot for BMI vs Glucose
display(df.select("BMI", "Glucose"))


# COMMAND ----------

# Convert Spark DataFrame to Pandas
df_pd = df.toPandas()

# Separate features and target
X = df_pd.drop("Outcome", axis=1)  # all columns except Outcome
y = df_pd["Outcome"]               # target column

# Split into train and test sets
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)


# COMMAND ----------

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Create the model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train, y_train)


# COMMAND ----------

# Predict on the test set
y_pred = model.predict(X_test)


# COMMAND ----------

# Accuracy
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

# Detailed classification report
print("Classification Report:\n", classification_report(y_test, y_pred))


# COMMAND ----------

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Compute confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Plot
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Diabetes Prediction")
plt.show()
