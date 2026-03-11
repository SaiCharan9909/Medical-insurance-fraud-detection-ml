from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# load model
model = joblib.load("models/svm_model.pkl")
scaler = joblib.load("models/scaler.pkl")

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    sample = np.load("models/sample_input.npy")

    features = sample.reshape(1,-1)

    features = scaler.transform(features)

    prediction = model.predict(features)

    if prediction[0] == 1:
        result = "Fraudulent Claim Detected"
    else:
        result = "Legitimate Claim"

    return render_template("index.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)