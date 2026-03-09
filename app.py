from flask import Flask, request, render_template
import pandas as pd
import pickle

app = Flask(__name__)


def get_cleaned_data(form_data):

    gestation = float(form_data.get('gestation'))
    parity = float(form_data.get('parity'))
    age = float(form_data.get('age'))
    height = float(form_data.get('height'))
    weight = float(form_data.get('weight'))
    smoke = float(form_data.get('smoke'))

    cleaned_data = {
        "gestation": [gestation],
        "parity": [parity],
        "age": [age],
        "height": [height],
        "weight": [weight],
        "smoke": [smoke]
    }

    return cleaned_data


@app.route('/', methods=['GET'])
def home():
    return render_template("index.html")


@app.route("/predict", methods=['POST'])
def get_predict():

    # ❌ WRONG: request.form()
    # ✅ CORRECT:
    baby_data_form = request.form

    baby_data_cleaned = get_cleaned_data(baby_data_form)

    # convert into dataframe
    baby_df = pd.DataFrame(baby_data_cleaned)

    # load machine learning model
    with open("model/model.pkl", 'rb') as obj:
        model = pickle.load(obj)

    # make prediction
    prediction = model.predict(baby_df)
    prediction = round(float(prediction[0]), 2)

    return render_template("index.html", prediction=prediction)


if __name__ == '__main__':
    app.run(debug=True)