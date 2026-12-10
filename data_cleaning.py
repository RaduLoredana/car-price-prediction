import pandas as pd

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.rename(columns={'mileage(kilometers)': 'mileage_km', 'volume(cm3)': 'volume_cm3'})
    df = df.drop_duplicates().dropna(subset=['priceUSD'])
    for col in ['priceUSD', 'year', 'mileage_km', 'volume_cm3']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df[(df['priceUSD'] >= 300) & (df['priceUSD'] <= 250000)]
    df = df[(df['year'] >= 1970) & (df['year'] <= 2026)]
    df = df[(df['mileage_km'] >= 0) & (df['mileage_km'] <= 1500000)]
    cat_cols = ['make', 'model', 'condition', 'fuel_type', 'color', 'transmission', 'drive_unit', 'segment']
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().str.strip().replace({'nan': None, 'none': None, '': None})
    return df.reset_index(drop=True)

if __name__ == "__main__":
    print(clean_data(pd.read_csv("data/cars.csv")).shape)
