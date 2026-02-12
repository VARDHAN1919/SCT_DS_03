# Decision Tree Classifier using Bank Marketing Dataset

import pandas as pd
import urllib.request
import zipfile
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

# --------------------------------------------------
# Step 1: Download dataset from UCI repository
# --------------------------------------------------
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank.zip"
urllib.request.urlretrieve(url, "bank.zip")

# --------------------------------------------------
# Step 2: Extract ZIP file
# --------------------------------------------------
with zipfile.ZipFile("bank.zip", "r") as zip_ref:
    zip_ref.extractall()

# --------------------------------------------------
# Step 3: Load CSV file
# --------------------------------------------------
data = pd.read_csv("bank.csv", sep=';')

print("First 5 rows:")
print(data.head())

print("\nDataset Shape:", data.shape)

# --------------------------------------------------
# Step 4: Convert categorical data to numeric
# --------------------------------------------------
label_encoder = LabelEncoder()

for column in data.columns:
    if data[column].dtype == 'object':
        data[column] = label_encoder.fit_transform(data[column])

# --------------------------------------------------
# Step 5: Split dataset
# --------------------------------------------------
X = data.drop('y', axis=1)
y = data['y']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------
# Step 6: Train Decision Tree model
# --------------------------------------------------
model = DecisionTreeClassifier(criterion='entropy', max_depth=5)
model.fit(X_train, y_train)

# --------------------------------------------------
# Step 7: Predictions
# --------------------------------------------------
y_pred = model.predict(X_test)

# --------------------------------------------------
# Step 8: Evaluation
# --------------------------------------------------
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# --------------------------------------------------
# Step 9: Visualize Decision Tree
# --------------------------------------------------
plt.figure(figsize=(20,10))
plot_tree(model, feature_names=X.columns, class_names=["No", "Yes"], filled=True)
plt.show()
