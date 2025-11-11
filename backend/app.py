import pandas as pd
import numpy as np
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import sys
import xgboost as xgb

# --- Get Base Directory for Robust File Loading ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
def load_file(filename):
    """Creates a reliable path to a file within the backend directory."""
    return os.path.join(BASE_DIR, filename)

# --- CRITICAL: Needed for unpickling ---
class MeanPredictor(xgb.XGBRegressor):
    def fit(self, X, y):
        self.mean_value = np.mean(y)
        return self
    def predict(self, X):
        return np.full(X.shape[0], self.mean_value)
# --- END FIX ---


# --- 1. Initialize The App ---
app = Flask(__name__)
CORS(app)

# --- CONFIGURATION ---
CATEGORIES = ['large', 'mid', 'small', 'psu', 'gold']
CATEGORY_TITLES = {
    'large': 'Large Cap Fund', 'mid': 'Mid Cap Fund', 'small': 'Small Cap Fund', 
    'psu': 'PSU Cap Fund', 'gold': 'Gold/Silver Fund'
}
HORIZON_MAP = {'1M': 30, '6M': 180, '1Y': 365} 
STEPS_MAP = {30: 1, 180: 6, 365: 12} 

# --- CANONICAL FEATURE LIST ---
BASE_FEATURES = [
    'Inflation', 'Repo_Rate', 'Year', 'Month', 'Day', 'VIX',
    'lag_return_30d', 'lag_return_90d', 'lag_return_180d', 
    'lag_return_365d', 'rolling_std_90d', 'rolling_mean_30d', 
    'rolling_mean_90d', 'Net_FII_RsCrore'
]

# --- Category-Specific Clipping Ranges (Must match final train_all_models.py) ---
CLIPPING_RANGES = {
    'large': (-10.0, 15.0), 
    'mid': (-7.0, 7.0),    
    'small': (-7.0, 7.0),  
    'psu': (-5.0, 5.0),    
    'gold': (-5.0, 5.0)    
}


# --- 2. Load All Models, Scalers, and Data at Startup (UNCHANGED) ---
print("--- Loading AI Models, Scalers, and Data (15 Models Total) ---")
MODELS = {}
SCALERS = {}
DATA = {}

try:
    for category in CATEGORIES:
        DATA[category] = pd.read_csv(load_file(f'{category}_cap_with_features.csv'), parse_dates=['Date'])
        
        for alias, horizon in HORIZON_MAP.items():
            key = f'{category}_{horizon}d'
            model_filename = f'{category}_cap_predictor_{horizon}d.joblib'
            scaler_filename = f'{category}_cap_scaler_{horizon}d.joblib'
            
            MODELS[key] = joblib.load(load_file(model_filename))
            SCALERS[key] = joblib.load(load_file(scaler_filename))
            
    print("✅ All 15 models and scalers loaded successfully.")

except Exception as e:
    print(f"❌ FATAL ERROR during startup: Could not load required files. Ensure all models were trained. Error: {e}")
    sys.exit(1)

# --------------------------------------------------------------------------------
# --- 3A. GOLD/ONE-SHOT PREDICTION LOGIC (Based on your stable version) ---
# --------------------------------------------------------------------------------

def generate_gold_prediction(category, fund_name, horizon_days):
    """
    Performs a single, one-shot prediction for Gold (or any category) 
    using the specific N-day model (30d, 180d, or 365d).
    This logic is stable for Gold because it avoids recursion.
    """
    
    model_key = f'{category}_{horizon_days}d'
    model = MODELS.get(model_key)
    scaler = SCALERS.get(model_key)
    df_raw = DATA.get(category)
    
    # 1. Filter Data and prepare for feature creation 
    fund_rows = df_raw[df_raw['Fund_Name'].str.contains(fund_name, case=False, na=False)].copy()
    
    if fund_rows.empty:
        return None, None, f"Fund '{fund_name}' not found in {category} data."
    
    fund_rows = fund_rows.set_index('Date').sort_index()

    if fund_rows['Month'].dtype == object:
         fund_rows['Month'] = pd.to_datetime(fund_rows['Month'], format='%b').dt.month

    # --- CRITICAL FEATURE RE-CREATION (Must Match Trainer) ---
    fund_rows['lag_return_30d'] = fund_rows['NAV'].pct_change(periods=30) * 100
    fund_rows['lag_return_90d'] = fund_rows['NAV'].pct_change(periods=90) * 100
    fund_rows['lag_return_180d'] = fund_rows['NAV'].pct_change(periods=180) * 100
    fund_rows['lag_return_365d'] = fund_rows['NAV'].pct_change(periods=365) * 100 

    fund_rows['Daily_Return'] = fund_rows['NAV'].pct_change() * 100
    fund_rows['rolling_std_90d'] = fund_rows['Daily_Return'].rolling(window=90).std()
    fund_rows['rolling_mean_30d'] = fund_rows['Daily_Return'].rolling(window=30).mean()
    fund_rows['rolling_mean_90d'] = fund_rows['Daily_Return'].rolling(window=90).mean()
    fund_rows.drop(columns=['Daily_Return'], inplace=True, errors='ignore')
    # ------------------------------------

    X_predict = fund_rows.tail(1).copy() 
    feature_cols = BASE_FEATURES.copy()
    
    # Gold-specific feature removal (Must match training)
    if category == 'gold':
        if 'Net_FII_RsCrore' in feature_cols: feature_cols.remove('Net_FII_RsCrore')
        if 'VIX' in feature_cols: feature_cols.remove('VIX') 
            
    X_predict = X_predict.dropna(subset=feature_cols)

    if X_predict.empty:
        return None, None, "Insufficient historical data to calculate all initial features."
    
    X_predict = X_predict[feature_cols] 

    # 3. Scale and Predict
    X_scaled = scaler.transform(X_predict)
    predicted_return = float(model.predict(X_scaled)[0])

    # Handle Gold Unshift (Tweedie fix)
    predict_shift = getattr(model, 'predict_shift_constant', 0.0)
    predicted_return = predicted_return - predict_shift 
    
    # Final Clipping (Safeguard)
    clip_low, clip_high = CLIPPING_RANGES[category]
    predicted_return = np.clip(predicted_return, clip_low, clip_high)
    
    # 4. Generate Simple Trajectory for Display (start NAV to end NAV)
    initial_nav = fund_rows['NAV'].iloc[-1]
    final_nav = initial_nav * (1 + predicted_return / 100.0)
    
    trajectory = [
        {'date': fund_rows.index[-1].strftime('%Y-%m-%d'), 'nav': initial_nav, 'step_return': 0.0},
        {'date': (fund_rows.index[-1] + pd.Timedelta(days=horizon_days)).strftime('%Y-%m-%d'), 'nav': final_nav, 'step_return': predicted_return}
    ]

    return predicted_return, trajectory, None


# --------------------------------------------------------------------------------
# --- 3B. RECURSIVE PREDICTION LOGIC (USED FOR NON-GOLD EQUITY FUNDS) ---
# --------------------------------------------------------------------------------

def predict_sequence(category, fund_rows, model_30d, scaler_30d, steps):
    """Performs recursive 30-day predictions for N steps."""
    
    # NOTE: Gold uses generate_gold_prediction() to avoid this unstable recursion.
    predict_shift = getattr(model_30d, 'predict_shift_constant', 0.0)
    
    latest_row = fund_rows.tail(1).copy()
    initial_nav = latest_row['NAV'].iloc[0]
    current_nav = initial_nav
    current_date = latest_row.index[0]

    feature_cols_template = BASE_FEATURES.copy() 
    current_features_vector = latest_row[feature_cols_template].iloc[0].to_dict()
    
    nav_trajectory = [{'date': current_date.strftime('%Y-%m-%d'), 'nav': initial_nav, 'step_return': 0.0}]
    
    clip_low, clip_high = CLIPPING_RANGES[category]
    
    for step in range(1, steps + 1):
        
        X_predict_step = pd.DataFrame([current_features_vector])
        X_scaled_step = scaler_30d.transform(X_predict_step)
        
        predicted_return = float(model_30d.predict(X_scaled_step)[0])
        
        predicted_return = predicted_return - predict_shift 
        
        clipped_return = np.clip(predicted_return, clip_low, clip_high)
        
        predicted_nav = current_nav * (1 + clipped_return / 100.0)
        current_date = current_date + pd.Timedelta(days=30)
        
        nav_trajectory.append({
            'date': current_date.strftime('%Y-%m-%d'), 
            'nav': predicted_nav,
            'step_return': clipped_return 
        })
        
        current_nav = predicted_nav
        
        # Update Recursive Feature with the CLIPPED Return for stability
        current_features_vector['lag_return_30d'] = clipped_return
        
        # Update temporal features
        current_features_vector['Year'] = current_date.year
        current_features_vector['Month'] = current_date.month
        current_features_vector['Day'] = current_date.day
        
    final_return = (current_nav / initial_nav - 1) * 100.0
    
    return final_return, nav_trajectory

# --------------------------------------------------------------------------------
# --- 4. Main Prediction Logic (Router) ---
# --------------------------------------------------------------------------------

def generate_prediction_data(category, fund_name, horizon_days):
    """
    Decides whether to use the recursive model (Equity) or the stable one-shot model (Gold).
    """

    if category == 'gold':
        
        return generate_gold_prediction(category, fund_name, horizon_days)
        
    # --- For Equity Funds (Large, Mid, Small, PSU): Recursive Model ---
    
    df_raw = DATA.get(category)
    model_key_30d = f'{category}_{30}d' 
    model_30d = MODELS.get(model_key_30d)
    scaler_30d = SCALERS.get(model_key_30d)

    if df_raw is None or model_30d is None or scaler_30d is None:
        return None, None, "Internal server error: 30-day model, scaler, or data not found."
    
    # 1. Filter Data and prepare for feature creation 
    fund_rows = df_raw[
        df_raw['Fund_Name'].str.contains(fund_name, case=False, na=False)
    ].copy()
    
    if fund_rows.empty:
        return None, None, f"Fund '{fund_name}' not found in {category} data."
    
    fund_rows = fund_rows.set_index('Date').sort_index()

    
    if fund_rows['Month'].dtype == object:
         fund_rows['Month'] = pd.to_datetime(fund_rows['Month'], format='%b').dt.month

    # --- CRITICAL FEATURE RE-CREATION  ---
    fund_rows['lag_return_30d'] = fund_rows['NAV'].pct_change(periods=30) * 100
    fund_rows['lag_return_90d'] = fund_rows['NAV'].pct_change(periods=90) * 100
    fund_rows['lag_return_180d'] = fund_rows['NAV'].pct_change(periods=180) * 100
    fund_rows['lag_return_365d'] = fund_rows['NAV'].pct_change(periods=365) * 100 

    fund_rows['Daily_Return'] = fund_rows['NAV'].pct_change() * 100
    fund_rows['rolling_std_90d'] = fund_rows['Daily_Return'].rolling(window=90).std()
    fund_rows['rolling_mean_30d'] = fund_rows['Daily_Return'].rolling(window=30).mean()
    fund_rows['rolling_mean_90d'] = fund_rows['Daily_Return'].rolling(window=90).mean()
    fund_rows.drop(columns=['Daily_Return'], inplace=True, errors='ignore')
    # ------------------------------------

    X_predict = fund_rows.tail(1).copy() 
    feature_cols = BASE_FEATURES.copy()
    
    
    
    X_predict = X_predict.dropna(subset=feature_cols)

    if X_predict.empty:
        return None, None, "Insufficient historical data to calculate all initial features."
    
    X_predict = X_predict[feature_cols] 

    steps = STEPS_MAP.get(horizon_days, 1) 
    
    # Call the recursive predictor
    final_return, nav_trajectory = predict_sequence(
        category, fund_rows, model_30d, scaler_30d, steps
    )
    
    return final_return, nav_trajectory, None


# --- 5. The Main Prediction API Route ---
@app.route('/predict', methods=['GET'])
def predict():
    category = request.args.get('category')
    fund_name_raw = request.args.get('fund_name')
    horizon_alias = request.args.get('horizon', '6M')
    
    if category not in CATEGORIES or not fund_name_raw or horizon_alias not in HORIZON_MAP:
        return jsonify({'error': 'Invalid request parameters.'}), 400
        
    fund_name = fund_name_raw.replace('+', ' ')
    horizon_days = HORIZON_MAP[horizon_alias]

    final_return, nav_trajectory, error = generate_prediction_data(
        category, fund_name, horizon_days
    )
    
    if error:
        return jsonify({'error': error}), 500
    
    # Calculate the total return percentage and trajectory for the graph
    return jsonify({
        'category': category,
        'category_title': CATEGORY_TITLES[category],
        'fund_name': fund_name,
        'horizon_alias': horizon_alias,
        'predicted_return': round(final_return, 2), # Total return for the whole period
        'prediction_units': '%',
        'nav_trajectory': nav_trajectory # List of {date, nav, step_return} for the graph
    })

# --- 6. Simple Health Check/Welcome Route (UNCHANGED) ---
@app.route('/', methods=['GET'])
def index():
    return jsonify({
        'message': 'AI Mutual Fund Predictor API is running.',
        'available_categories': CATEGORIES,
        'available_horizons': list(HORIZON_MAP.keys())
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)