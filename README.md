# Fraud Detection in Medical Insurance Claim System Using Machine Learning

## Overview

Insurance fraud is a major issue that results in financial losses for insurance companies. Detecting fraudulent claims manually can be difficult due to the large number of claims processed every day.

This project demonstrates how machine learning can be used to assist in detecting potentially fraudulent insurance claims. A Support Vector Machine (SVM) model is trained using insurance claim data to classify whether a claim is legitimate or fraudulent. A simple web interface built with Flask is also included to demonstrate how the trained model can be used for fraud prediction.

## Dataset

The project uses an insurance claims dataset containing information related to customers, policies, and claim details. These features are used to train a classification model capable of identifying suspicious claims.

## Methodology

The system follows a standard machine learning workflow:

Dataset  
→ Data preprocessing  
→ Feature scaling  
→ Train-test split  
→ Model training using Support Vector Machine (SVM)  
→ Model evaluation  
→ Fraud prediction through a web interface

## Project Structure

medical_insurance_fraud_detection

│

├── dataset  
│   └── insurance_claims.csv  

├── models  
│   ├── svm_model.pkl  
│   ├── scaler.pkl  
│   └── sample_input.npy  

├── results  
│   └── confusion_matrix.png  

├── src  
│   ├── model_training.py  
│   └── visualize_results.py  

├── templates  
│   └── index.html  

├── app.py  

└── README.md  

## Technologies Used

Python  
Scikit-learn  
Pandas  
Flask  
Matplotlib  
Bootstrap  

## Output

The project produces the following outputs:

- Trained machine learning model  
- Confusion matrix visualization  
- Web interface for fraud prediction