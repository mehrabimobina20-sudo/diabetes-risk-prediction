from flask import Flask, render_template, request
import pickle
import pandas as pd

app =Flask(__name__)

with open("diabetes_model.pkl", "rb") as file:
    model = pickle.load(file)

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    probability = None

    if request.method == "POST":
        glucose = float(request.form["glucose"])
        bmi = float(request.form["bmi"])
        blood_pressure = float(request.form["blood_pressure"])
        age = float(request.form["age"])

        data = pd.DataFrame(
            [[glucose, bmi, blood_pressure, age]],
            columns=["Glucose", "BMI", "BloodPressure", "Age"]
        )

        prediction = model.predict(data)[0]
        probability = round(model.predict_proba(data)[0][1] * 100, 1)

        if prediction == 1:
            result = "احتمال خطر دیابت در این مدل بیشتر است."
        else:
            result = "احتمال خطر دیابت در این مدل کمتر است."

    
    return render_template("index.html", result=result, probability=probability)

if __name__ == "__main__":
    app.run(debug=True)