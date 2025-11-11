import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
import joblib
import warnings
warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
FILES_TO_TRAIN = {
    'large': 'large_cap_with_features.csv',
    'mid': 'mid_cap_with_features.csv',
    'small': 'small_cap_with_features.csv',
    'psu': 'psu_cap_with_features.csv',
    'gold': 'gold_cap_with_features.csv'
}
HORIZONS = [30, 180, 365]

# --- CANONICAL FEATURE LIST ---
BASE_FEATURES = [
    'Inflation', 'Repo_Rate', 'Year', 'Month', 'Day', 'VIX',
    'lag_return_30d', 'lag_return_90d', 'lag_return_180d',
    'lag_return_365d', 'rolling_std_90d', 'rolling_mean_30d',
    'rolling_mean_90d', 'Net_FII_RsCrore'
]

print("\n--- 🚀 Starting Final Model Training ---\n")

# ================================================================
# MAIN TRAINING LOOP
# ================================================================
for category, filename in FILES_TO_TRAIN.items():
    try:
        df = pd.read_csv(filename, parse_dates=['Date']).set_index('Date').sort_index()
    except FileNotFoundError:
        print(f"❌ File not found: {filename}. Skipping {category}.")
        continue

    # --- Category-Specific Parameters ---
    BASE_SHIFT_CONSTANT = 0.0 
    
    if category == 'large':
       
        base_lambda = 10.0
        clip_30d = (-10.0, 15.0)
        clip_180d = (-20.0, 30.0)
        clip_365d = (-30.0, 50.0)
        max_depth_search = [2, 3]
        learning_rate_search = [0.01, 0.03]
        xgb_objective = 'reg:squarederror'
        param_tweedie = {}
        current_features = BASE_FEATURES.copy()
    elif category == 'gold':
        
        BASE_SHIFT_CONSTANT = 15.0 
        base_lambda = 10.0 
        xgb_objective = 'reg:tweedie'
        param_tweedie = {'tweedie_variance_power': [1.5, 1.7, 2.0]}
        current_features = BASE_FEATURES.copy()
        current_features.remove('Net_FII_RsCrore')
        if 'VIX' in current_features:
             current_features.remove('VIX')
        
        clip_30d = (-5.0, 5.0) 
        clip_180d = (-10.0, 15.0)
        clip_365d = (-15.0, 25.0)
        max_depth_search = [2, 3] 
        learning_rate_search = [0.01, 0.03] 
    else:
        # MID, SMALL, PSU SETTINGS 
        base_lambda = 100.0 
        max_depth_search = [2]
        learning_rate_search = [0.005, 0.01] 
        xgb_objective = 'reg:squarederror'
        param_tweedie = {}
        current_features = BASE_FEATURES.copy()

        if category in ['mid', 'small']:
            clip_30d = (-7.0, 7.0) 
        elif category == 'psu':
            clip_30d = (-5.0, 5.0) 
        else: 
             clip_30d = (-10.0, 15.0) 

        clip_180d = (-15.0, 20.0)
        clip_365d = (-20.0, 35.0)


    for horizon in HORIZONS:
        print(f"\n🤖 Training model for: {category.upper()} CAP — {horizon} DAYS ")

        df_temp = df.copy()

        # ---------------- Target Definition and Clipping ----------------
        if df_temp['Month'].dtype == object:
            df_temp['Month'] = pd.to_datetime(df_temp['Month'], format='%b').dt.month

        # Target: Simple Percentage Return
        df_temp['Future_Return'] = (df_temp['NAV'].shift(-horizon) / df_temp['NAV'] - 1) * 100
        
        
        if horizon == 30:
            df_temp['Future_Return'] = df_temp['Future_Return'].clip(lower=clip_30d[0], upper=clip_30d[1])
        elif horizon == 180:
            df_temp['Future_Return'] = df_temp['Future_Return'].clip(lower=clip_180d[0], upper=clip_180d[1])
        else: # 365d
            df_temp['Future_Return'] = df_temp['Future_Return'].clip(lower=clip_365d[0], upper=clip_365d[1])
            
        # SHIFT TARGET VARIABLE FOR GOLD ONLY
        if category == 'gold':
            df_temp['Future_Return'] = df_temp['Future_Return'] + BASE_SHIFT_CONSTANT
            
            # Safety check:
            if (df_temp['Future_Return'] < 0).any():
                 raise ValueError("FATAL: Shifted Gold target variable is still negative. Check constant/data.")
                 
        # Lag and Rolling features creation (UNCHANGED)
        df_temp['lag_return_30d'] = df_temp['NAV'].pct_change(periods=30) * 100
        df_temp['lag_return_90d'] = df_temp['NAV'].pct_change(periods=90) * 100
        df_temp['lag_return_180d'] = df_temp['NAV'].pct_change(periods=180) * 100
        df_temp['lag_return_365d'] = df_temp['NAV'].pct_change(periods=365) * 100
        df_temp['Daily_Return'] = df_temp['NAV'].pct_change() * 100
        df_temp['rolling_std_90d'] = df_temp['Daily_Return'].rolling(window=90).std()
        df_temp['rolling_mean_30d'] = df_temp['Daily_Return'].rolling(window=30).mean()
        df_temp['rolling_mean_90d'] = df_temp['Daily_Return'].rolling(window=90).mean()
        df_temp.drop(columns=['Daily_Return', 'Return'], inplace=True, errors='ignore')

        # Drop invalid rows
        df_temp.dropna(subset=['Future_Return'] + current_features, inplace=True)

        # ---------------- Training Logic ----------------
        X = df_temp[current_features]
        y = df_temp['Future_Return'] 

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        tscv = TimeSeriesSplit(n_splits=5)

        xgb_regressor = xgb.XGBRegressor(objective=xgb_objective, n_estimators=2000, random_state=42, n_jobs=-1, 
                                        reg_lambda=base_lambda, reg_alpha=0.5,
                                        tree_method='hist')

        param_grid = {
            'max_depth': max_depth_search, 
            'learning_rate': learning_rate_search,
            'subsample': [0.7, 0.8],
            'reg_lambda': [base_lambda, base_lambda * 2, base_lambda * 5], 
            'gamma': [0.1, 1.0],
            **param_tweedie
        }

        search = RandomizedSearchCV(
            estimator=xgb_regressor, param_distributions=param_grid, n_iter=10, 
            scoring='neg_root_mean_squared_error', cv=tscv, verbose=0, random_state=42, n_jobs=-1
        )
        
        search.fit(X_scaled, y)
        best_params = search.best_params_

         
        split_index = int(len(X_scaled) * 0.8)
        X_train, X_test = X_scaled[:split_index], X_scaled[split_index:]
        y_train, y_test = y[:split_index], y[split_index:]

        final_model = xgb.XGBRegressor(
            objective=xgb_objective, n_estimators=3000, random_state=42, n_jobs=-1, **best_params,
            early_stopping_rounds=50 
        )

        final_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        
        y_pred = final_model.predict(X_test)
        
        
        if category == 'gold':
            y_pred = y_pred - BASE_SHIFT_CONSTANT
            y_test = y_test - BASE_SHIFT_CONSTANT
            
        rmse_squared = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(rmse_squared)
        
        print(f"✅ Training complete — Test RMSE (Simple % Return): {rmse:.3f}")

        
        model_filename = f'{category}_cap_predictor_{horizon}d.joblib'
        scaler_filename = f'{category}_cap_scaler_{horizon}d.joblib'
        
        
        if category == 'gold':
            final_model.predict_shift_constant = BASE_SHIFT_CONSTANT
            
        joblib.dump(final_model, model_filename)
        joblib.dump(scaler, scaler_filename)

        print(f"💾 Saved model: {model_filename}")
        print(f"💾 Saved scaler: {scaler_filename}")

print("\n--- ✅ All 15 optimized models trained and saved successfully ---")