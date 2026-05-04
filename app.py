from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    price = float(request.form["price"])
    discount = float(request.form["discount"])
    age = float(request.form["age"])
    shipping = request.form["shipping"]

    # Prepare input
    input_dict = {col: 0 for col in columns}

    if "Product_Price" in input_dict:
        input_dict["Product_Price"] = price
    if "Discount" in input_dict:
        input_dict["Discount"] = discount
    if "Age" in input_dict:
        input_dict["Age"] = age
    if "Shipping_Method_Express" in input_dict:
        input_dict["Shipping_Method_Express"] = 1 if shipping == "Express" else 0

    input_df = pd.DataFrame([input_dict])

    prediction = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    result = "High Chance of Return" if prediction == 1 else "Low Chance of Return"

    return render_template("index.html", prediction_text=result, probability=round(prob*100,2))

if __name__ == "__main__":
    app.run(debug=True)
