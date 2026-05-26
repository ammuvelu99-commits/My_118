from flask import Flask, request, jsonify
import joblib

app_ms = Flask(__name__)

# Load model
model = joblib.load("my_trained_housing_model.pkl")

@app_ms.route("/")
def home():
    return "House Price Prediction API"

@app_ms.route("/predict", methods=["POST"])
def predict():

    data = request.json

    size = data["size"]

    prediction = model.predict([[size]])

    return jsonify({
        "house_size": size,
        "predicted_price": float(prediction[0])
    })

if __name__ == "__main__":
    app_ms.run(debug=True)