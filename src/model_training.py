import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

print("Loading dataset...")

data = pd.read_csv("../dataset/insurance_claims.csv")

print("Cleaning dataset...")

# convert fraud column
data['fraud_reported'] = data['fraud_reported'].map({'Y':1,'N':0})

# remove date column
data = data.drop(columns=['incident_date'])

# convert categorical columns
data = pd.get_dummies(data)

print("Preparing features...")

X = data.drop("fraud_reported",axis=1)
y = data["fraud_reported"]

print("Splitting dataset...")

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

print("Scaling features...")

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Training SVM model...")

model = SVC(kernel='linear')

model.fit(X_train,y_train)

print("Evaluating model...")

pred = model.predict(X_test)

print("Accuracy:",accuracy_score(y_test,pred))
print("Precision:",precision_score(y_test,pred))
print("Recall:",recall_score(y_test,pred))
print("F1 Score:",f1_score(y_test,pred))

cm = confusion_matrix(y_test,pred)

print("Confusion Matrix:")
print(cm)

print("Saving model...")

joblib.dump(model,"../models/svm_model.pkl")
joblib.dump(scaler,"../models/scaler.pkl")

# save one sample input for website demo
np.save("../models/sample_input.npy",X_test[0])

print("Training completed successfully!")