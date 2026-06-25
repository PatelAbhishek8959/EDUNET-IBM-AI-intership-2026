# ============================================================
# app.py — Flask Backend for Crop Recommendation System
# Run this file in PyCharm to start the server
# Visit: http://127.0.0.1:5000
# ============================================================

from flask import Flask, request, render_template, jsonify
import numpy as np
import pickle

app = Flask(__name__)

# Load trained model and label encoder
model = pickle.load(open('crop_model.pkl', 'rb'))
le    = pickle.load(open('label_encoder.pkl', 'rb'))

# Crop emoji mapping for fun UI display
CROP_EMOJI = {
    'rice': '🌾', 'maize': '🌽', 'chickpea': '🫘', 'kidneybeans': '🫘',
    'pigeonpeas': '🌿', 'mothbeans': '🌿', 'mungbean': '🌿',
    'blackgram': '🌿', 'lentil': '🫘', 'pomegranate': '🍎',
    'banana': '🍌', 'mango': '🥭', 'grapes': '🍇', 'watermelon': '🍉',
    'muskmelon': '🍈', 'apple': '🍏', 'orange': '🍊', 'papaya': '🍈',
    'coconut': '🥥', 'cotton': '🌸', 'jute': '🌿', 'coffee': '☕'
}

# Farming tips per crop
CROP_TIPS = {
    'rice':        'Requires high water. Best in humid, warm climate.',
    'maize':       'Needs well-drained soil. Moderate rainfall is ideal.',
    'chickpea':    'Drought tolerant. Grows well in cool dry season.',
    'kidneybeans': 'Needs well-drained fertile soil. Avoid waterlogging.',
    'pigeonpeas':  'Drought resistant. Ideal for semi-arid regions.',
    'mothbeans':   'Very drought tolerant. Thrives in sandy soil.',
    'mungbean':    'Short duration crop. Suitable for spring/summer.',
    'blackgram':   'Grows in warm humid climate. Avoid heavy rainfall.',
    'lentil':      'Cool season crop. Well-drained loamy soil preferred.',
    'pomegranate': 'Drought hardy. Grows in dry to semi-arid climate.',
    'banana':      'Needs high humidity and regular watering.',
    'mango':       'Tropical crop. Well-drained deep soil preferred.',
    'grapes':      'Requires well-drained soil and warm dry summer.',
    'watermelon':  'Needs sandy loam soil and full sunlight.',
    'muskmelon':   'Warm season crop. Needs dry weather during ripening.',
    'apple':       'Cool climate needed. Well-drained loamy soil preferred.',
    'orange':      'Subtropical. Needs moderate rainfall and good drainage.',
    'papaya':      'Tropical. Needs warm temperature and regular watering.',
    'coconut':     'Coastal crop. Thrives in sandy soil with high humidity.',
    'cotton':      'Warm climate. Well-drained black soil is ideal.',
    'jute':        'Needs warm humid climate and well-distributed rainfall.',
    'coffee':      'Needs cool temperature, high rainfall, and shade.'
}


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get values from HTML form
        N           = float(request.form['N'])
        P           = float(request.form['P'])
        K           = float(request.form['K'])
        temperature = float(request.form['temperature'])
        humidity    = float(request.form['humidity'])
        ph          = float(request.form['ph'])
        rainfall    = float(request.form['rainfall'])

        # Validate ranges
        if not (0 <= N <= 140):        raise ValueError("N must be 0–140")
        if not (5 <= P <= 145):        raise ValueError("P must be 5–145")
        if not (5 <= K <= 205):        raise ValueError("K must be 5–205")
        if not (8 <= temperature <= 44): raise ValueError("Temperature must be 8–44°C")
        if not (14 <= humidity <= 100):  raise ValueError("Humidity must be 14–100%")
        if not (3.5 <= ph <= 9.5):       raise ValueError("pH must be 3.5–9.5")
        if not (20 <= rainfall <= 300):  raise ValueError("Rainfall must be 20–300 mm")

        # Make prediction
        features   = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        prediction = model.predict(features)
        crop       = le.inverse_transform(prediction)[0]

        # Get confidence score
        proba      = model.predict_proba(features)[0]
        confidence = round(max(proba) * 100, 2)

        # Get top 3 alternative crops
        top3_idx   = np.argsort(proba)[::-1][:3]
        top3       = [(le.inverse_transform([i])[0], round(proba[i]*100, 1))
                      for i in top3_idx]

        emoji = CROP_EMOJI.get(crop.lower(), '🌱')
        tip   = CROP_TIPS.get(crop.lower(), 'Ensure proper irrigation and soil care.')

        return render_template('index.html',
                               prediction=crop.upper(),
                               confidence=confidence,
                               emoji=emoji,
                               tip=tip,
                               top3=top3,
                               N=N, P=P, K=K,
                               temperature=temperature,
                               humidity=humidity,
                               ph=ph,
                               rainfall=rainfall)

    except ValueError as e:
        return render_template('index.html', error=str(e))
    except Exception as e:
        return render_template('index.html', error="Something went wrong. Please check your inputs.")


if __name__ == '__main__':
    app.run(debug=True)