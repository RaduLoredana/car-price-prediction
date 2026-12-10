import os, joblib, numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from data_preprocessing import build_preprocessor
from model_training import load_and_split_data

def compare_models():
    print("Se incarca si preproceseaza datele...")
    X_train, X_test, y_train, y_test = load_and_split_data()
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=15, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1),
        "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=80, random_state=42)
    }
    results, best_model, best_mae, best__name_ = [], None, float("inf"), ""
    for _name_, reg in models.items():
        print(f"Se antreneaza {_name_}...")
        pipe = Pipeline(steps=[('preprocessor', build_preprocessor()), ('regressor', reg)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        results.append({"Model": _name_, "MAE ($)": round(mae, 2), "RMSE ($)": round(np.sqrt(mean_squared_error(y_test, preds)), 2), "R2": round(r2_score(y_test, preds), 4)})
        if mae < best_mae:
            best_mae, best_model, best__name_ = mae, pipe, _name_
    print("\n=== Comparatie Modele ===")
    print(pd.DataFrame(results).sort_values(by="MAE ($)").to_string(index=False))
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/car_price_model.joblib")
    print(f"\nCel mai bun model ({best__name_}) a fost salvat!")

if __name__ == "__main__":
    compare_models()
