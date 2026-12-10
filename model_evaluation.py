import joblib, numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from model_training import load_and_split_data
from feature_engineering import add_features

def evaluate():
    _, X_test, _, y_test = load_and_split_data()
    model = joblib.load("models/car_price_model.joblib")
    y_pred = model.predict(X_test)
    print(f"MAE:  {mean_absolute_error(y_test, y_pred):.2f} USD")
    print(f"MSE:  {mean_squared_error(y_test, y_pred):.2f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f} USD")
    print(f"R2:   {r2_score(y_test, y_pred):.4f}\n")
    comp = pd.DataFrame({'Pret real ($)': y_test.values[:5], 'Pret estimat ($)': np.round(y_pred[:5], 2), 'Eroare ($)': np.round(np.abs(y_test.values[:5] - y_pred[:5]), 2)})
    print(comp.to_string(index=False))
    sample = add_features(pd.DataFrame([{'make': 'volkswagen', 'model': 'golf', 'year': 2014, 'condition': 'with mileage', 'mileage_km': 180000, 'fuel_type': 'diesel', 'volume_cm3': 1600, 'color': 'black', 'transmission': 'mechanics', 'drive_unit': 'front-wheel drive', 'segment': 'c'}]))
    print(f"\nPredictie VW Golf 2014: {model.predict(sample)[0]:.2f} USD")

if __name__ == "__main__":
    evaluate()
