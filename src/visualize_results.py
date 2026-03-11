import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# load model
model = joblib.load("../models/svm_model.pkl")
scaler = joblib.load("../models/scaler.pkl")

# load dataset
data = pd.read_csv("../dataset/insurance_claims.csv")

# preprocess target
data["fraud_reported"] = data["fraud_reported"].map({"Y":1,"N":0})

# encode categorical columns
for column in data.select_dtypes(include=["object"]).columns:
    le = LabelEncoder()
    data[column] = le.fit_transform(data[column].astype(str))

X = data.drop("fraud_reported", axis=1)
y = data["fraud_reported"]

# scale features
X = scaler.transform(X)

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# predictions
y_pred = model.predict(X_test)

# confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.title("Fraud Detection Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("../results/confusion_matrix.png")
plt.show()