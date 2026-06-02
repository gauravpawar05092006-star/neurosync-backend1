from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import pandas as pd
import os

app = Flask(__name__)
CORS(app)

# Load the trained AI and the expected layout of data
try:
    with open('rf_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('rf_features.pkl', 'rb') as f:
        expected_columns = pickle.load(f)
    print("✅ Model loaded successfully.")
except FileNotFoundError:
    print("❌ Error: Run train.py first to generate the model files.")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1. Get user data from Frontend
        data = request.json
        df = pd.DataFrame([data])
        
        # 2. Ensure numbers are explicitly treated as floats/ints
        numeric_cols = ['Age', 'Heart_Rate', 'Blood_Pressure_Systolic', 'Blood_Pressure_Diastolic', 
                        'Stress_Level_Biosensor', 'Stress_Level_Self_Report', 'Study_Hours', 
                        'Project_Hours', 'Family_members']
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

        # 3. Dynamic Feature Engineering
        df['Total_Academic_Hours'] = df['Study_Hours'] + df['Project_Hours']
        df['Pulse_Pressure'] = df['Blood_Pressure_Systolic'] - df['Blood_Pressure_Diastolic']
        df['Stress_Difference'] = df['Stress_Level_Self_Report'] - df['Stress_Level_Biosensor']
        
        activity_map = {'Low': 0, 'Moderate': 1, 'High': 2}
        df['Physical_Activity_Num'] = df['Physical_Activity'].map(activity_map).fillna(0)
        
        # 4. One-Hot Encoding for text choices (Mood, Sleep, etc.)
        df = pd.get_dummies(df)
        
        # 5. Align columns perfectly with the trained model
        for col in expected_columns:
            if col not in df.columns:
                df[col] = 0
        df = df[expected_columns]
        
        # 6. Predict & Return
        prediction = model.predict(df)[0]
        
        return jsonify({
            'status': 'success',
            'health_risk': prediction
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

if __name__ == '__main__':
    print("🚀 Starting API server on http://localhost:5000")
    app.run(debug=True, port=5000)