from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Load trained model
try:
    model = joblib.load('models/model.pkl')
    print("Model loaded successfully!")
except:
    model = None
    print("Model not found. Please train the model first.")

@app.route('/')
def home():
    return """
    <html>
        <body>
            <h1>House Price Prediction</h1>
            <form action="/predict" method="post">
                Bedrooms: <input type="number" name="bedrooms" required><br>
                Bathrooms: <input type="number" name="bathrooms" required><br>
                Area (sq ft): <input type="number" name="area" required><br>
                Location (1-10): <input type="number" name="location" min="1" max="10" required><br>
                <input type="submit" value="Predict Price">
            </form>
        </body>
    </html>
    """

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        bedrooms = int(request.form['bedrooms'])
        bathrooms = int(request.form['bathrooms'])
        area = int(request.form['area'])
        location = int(request.form['location'])
        
        # Create feature array
        features = np.array([[bedrooms, bathrooms, area, location]])
        
        # Make prediction
        if model:
            prediction = model.predict(features)[0]
            return f"""
            <html>
                <body>
                    <h1>Prediction Result</h1>
                    <p>Predicted House Price: Rs. {prediction:,.2f}</p>
                    <a href="/">Back to Prediction</a>
                </body>
            </html>
            """
        else:
            return "Model not available. Please train the model first."
            
    except Exception as e:
        return f"Error: {str(e)}"

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json()
        features = np.array([[
            data['bedrooms'],
            data['bathrooms'],
            data['area'],
            data['location']
        ]])
        
        if model:
            prediction = model.predict(features)[0]
            return jsonify({
                'predicted_price': float(prediction),
                'status': 'success'
            })
        else:
            return jsonify({'error': 'Model not available', 'status': 'error'})
            
    except Exception as e:
        return jsonify({'error': str(e), 'status': 'error'})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)