"""
Flask Web Application — Phishing URL Detector
"""

import os
import pickle
from flask import Flask, render_template, request, jsonify
from feature_extractor import extract_features

app = Flask(__name__)

MODEL_PATH   = 'model/phishing_model.pkl'
SCALER_PATH  = 'model/scaler.pkl'
NAME_PATH    = 'model/best_model_name.txt'
FEATS_PATH   = 'model/feature_cols.pkl'


def load_artifacts():
    with open(MODEL_PATH,  'rb') as f: model  = pickle.load(f)
    with open(SCALER_PATH, 'rb') as f: scaler = pickle.load(f)
    with open(FEATS_PATH,  'rb') as f: feats  = pickle.load(f)
    model_name = open(NAME_PATH).read().strip()
    return model, scaler, feats, model_name


@app.route('/')
def home():
    model_name = 'Not loaded'
    try:
        model_name = open(NAME_PATH).read().strip()
    except FileNotFoundError:
        pass
    charts_ready = all(os.path.exists(f'static/{c}') for c in [
        'confusion_matrices.png', 'model_comparison.png',
        'roc_curves.png', 'feature_importance.png'
    ])
    return render_template('index.html',
                           model_name=model_name,
                           charts_ready=charts_ready)


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    url  = (data.get('url') or '').strip()

    if not url:
        return jsonify({'error': 'Please enter a URL.'}), 400

    try:
        model, scaler, feat_cols, model_name = load_artifacts()
    except FileNotFoundError:
        return jsonify({'error': 'Model not found. Run python train_model.py first.'}), 500

    try:
        feat_dict = extract_features(url)
        feat_vals = [[feat_dict[c] for c in feat_cols]]

        # Logistic Regression needs scaled features
        if 'Logistic' in model_name:
            feat_vals = scaler.transform(feat_vals)

        pred  = model.predict(feat_vals)[0]
        proba = model.predict_proba(feat_vals)[0]

        return jsonify({
            'url':          url,
            'prediction':   int(pred),
            'label':        'PHISHING' if pred == 1 else 'LEGITIMATE',
            'phishing_prob': round(float(proba[1]) * 100, 2),
            'legit_prob':    round(float(proba[0]) * 100, 2),
            'confidence':    round(float(max(proba)) * 100, 2),
            'model_used':    model_name,
            'features':      feat_dict,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health')
def health():
    model_ready = os.path.exists(MODEL_PATH)
    return jsonify({'status': 'ok', 'model_ready': model_ready})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=True, host='0.0.0.0', port=port)
