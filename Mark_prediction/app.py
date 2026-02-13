from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained model
with open("model/ese_prediction_model.pkl", "rb") as file:
    model = pickle.load(file)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        attendance = float(request.form["attendance"])
        mse = float(request.form["mse"])

        input_data = pd.DataFrame({
            "Attendance": [attendance],
            "MSE": [mse]
        })

        prediction = model.predict(input_data)[0]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
