from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Feature order MUST match 02_train_model.ipynb exactly:
# [Age, Gender, Polyuria, Polydipsia, sudden weight loss, weakness,
#  visual blurring, Itching, Irritability, partial paresis, Alopecia, Obesity]

def calculate_bmi(height_ft, height_in, weight_kg):
    total_inches = (height_ft * 12) + height_in
    height_m = total_inches * 0.0254
    return round(weight_kg / (height_m ** 2), 1)

def get_bmi_category(bmi):
    if bmi < 18.5:  return 'Underweight'
    elif bmi < 25:  return 'Normal weight'
    elif bmi < 30:  return 'Overweight'
    else:           return 'Obese'

def get_risk_level(prob):
    if prob < 0.30:   return "Low"
    elif prob < 0.60: return "Moderate"
    else:             return "High"

def yn(val): return 1 if val == 'Yes' else 0

@app.route('/')
def home():
    return render_template('welcome.html')

@app.route('/check')
def check():
    return render_template('index.html', result=None)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        name   = request.form.get('name', '').strip() or 'there'
        age    = float(request.form['age'])
        gender = 1 if request.form['gender'] == 'Male' else 0

        height_ft = float(request.form['height_ft'])
        height_in = float(request.form['height_in'])
        weight_kg = float(request.form['weight_kg'])

        # Symptoms collected by the form
        polyuria        = yn(request.form['frequent_urination'])
        polydipsia      = yn(request.form['excessive_thirst'])
        weight_loss     = yn(request.form['weight_loss'])
        weakness        = yn(request.form['fatigue'])
        visual_blurring = yn(request.form['visual_blurring'])
        itching         = yn(request.form['itching'])
        irritability    = yn(request.form['irritability'])
        partial_paresis = yn(request.form['partial_paresis'])
        alopecia        = yn(request.form['alopecia'])

        # Extra context (not in model — used for flags only)
        high_bp          = request.form['high_bp'] == 'Yes'
        family_history   = request.form['family_history'] == 'Yes'
        physical_activity = request.form['physical_activity']
        glucose_raw      = request.form.get('glucose', '').strip()

        # BMI → Obesity feature
        bmi          = calculate_bmi(height_ft, height_in, weight_kg)
        bmi_category = get_bmi_category(bmi)
        obesity      = 1 if bmi >= 30 else 0

        # Build feature vector — same order as training
        features = np.array([[
            age, gender,
            polyuria, polydipsia, weight_loss, weakness,
            visual_blurring, itching, irritability,
            partial_paresis, alopecia, obesity
        ]])

        features_scaled = scaler.transform(features)
        raw_prob = model.predict_proba(features_scaled)[0][1]

        # Optional glucose adjustment
        if glucose_raw:
            glucose_val = float(glucose_raw)
            if glucose_val >= 200:
                raw_prob = min(raw_prob + 0.20, 1.0)
            elif glucose_val >= 126:
                raw_prob = min(raw_prob + 0.10, 1.0)
            elif glucose_val < 100:
                raw_prob = max(raw_prob - 0.05, 0.0)

        raw_prob   = max(0.0, min(raw_prob, 1.0))
        risk_level = get_risk_level(raw_prob)
        prediction = 1 if risk_level == "High" else 0

        # Informational flags
        extra_risk_flags = []
        if high_bp:
            extra_risk_flags.append('High blood pressure')
        if family_history:
            extra_risk_flags.append('Family history of diabetes')
        if physical_activity == 'Inactive':
            extra_risk_flags.append('Inactive lifestyle')
        if bmi >= 30:
            extra_risk_flags.append(f'BMI {bmi} — Obese')
        elif bmi >= 25:
            extra_risk_flags.append(f'BMI {bmi} — Overweight')

        result = {
            'prediction':       int(prediction),
            'risk_level':       risk_level,
            'probability':      round(raw_prob * 100, 1),
            'bmi':              bmi,
            'bmi_category':     bmi_category,
            'name':             name,
            'extra_risk_flags': extra_risk_flags,
        }

        return render_template('index.html', result=result)

    except Exception as e:
        return render_template('index.html', result=None, error=str(e))

if __name__ == '__main__':
    app.run(debug=True)
