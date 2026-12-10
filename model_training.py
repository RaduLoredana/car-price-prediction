import os, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from data_cleaning import clean_data
from feature_engineering import add_features
from data_preprocessing import build_preprocessor, TARGET_COL

def load_and_split_data(csv_path="data/cars.csv"):
    df = add_features(clean_data(pd.read_csv(csv_path)))
    return train_test_split(df.drop(columns=[TARGET_COL]), df[TARGET_COL], test_size=0.2, random_state=42)

def train_and_save():
    X_train, X_test, y_train, y_test = load_and_split_data()
    pipe = Pipeline(steps=[('preprocessor', build_preprocessor()), ('regressor', RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1))])
    pipe.fit(X_train, y_train)
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipe, "models/car_price_model.joblib")
    print("Model salvat in models/car_price_model.joblib")

if __name__ == "__main__":
    train_and_save()
