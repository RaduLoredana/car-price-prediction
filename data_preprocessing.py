from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

TARGET_COL = 'priceUSD'
NUMERIC_FEATURES = ['year', 'mileage_km', 'volume_cm3', 'car_age', 'mileage_per_year', 'engine_volume_liters', 'is_newer_car', 'is_high_mileage']
CATEGORICAL_FEATURES = ['make', 'model', 'condition', 'fuel_type', 'color', 'transmission', 'drive_unit', 'segment', 'brand_model']

def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))])
    return ColumnTransformer(transformers=[('num', numeric_transformer, NUMERIC_FEATURES), ('cat', categorical_transformer, CATEGORICAL_FEATURES)])
