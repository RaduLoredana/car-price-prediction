import pandas as pd

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['car_age'] = 2026 - df['year']
    df['mileage_per_year'] = df['mileage_km'] / (df['car_age'] + 1)
    df['engine_volume_liters'] = df['volume_cm3'] / 1000.0
    df['is_newer_car'] = (df['car_age'] <= 5).astype(int)
    df['is_high_mileage'] = (df['mileage_km'] > 200000).astype(int)
    df['brand_model'] = df['make'].fillna('unknown') + "_" + df['model'].fillna('unknown')
    return df

if __name__ == "__main__":
    from data_cleaning import clean_data
    print(add_features(clean_data(pd.read_csv("data/cars.csv"))).shape)
