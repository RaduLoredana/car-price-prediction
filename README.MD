# Predicția prețului mașinilor second-hand

## 1. Descrierea proiectului
Acest proiect dezvoltă un sistem de Machine Learning (regresie) capabil să estimeze prețul real de piață (priceUSD) al unui autovehicul second-hand pe baza caracteristicilor sale tehnice și estetice.

## 2. Setul de date și observații din EDA
Setul de date cars.csv conține informații despre marcă, model, an de fabricație, kilometraj, combustibil, capacitate cilindrică, culoare, transmisie, tracțiune și segment.
- *Probleme identificate și rezolvate*:
  - Redenumirea coloanelor cu paranteze (mileage(kilometers) -> mileage_km, volume(cm3) -> volume_cm3).
  - Eliminarea duplicatelor și a valorilor extreme nerealiste (prețuri sub 300$ sau peste 250.000$, kilometraje peste 1.500.000 km).
  - Tratarea valorilor lipsă din drive_unit, segment și volume_cm3 prin imputare (mediană pentru numerice, cea mai frecventă valoare pentru categorice).
  - Standardizarea textului (litere mici, fără spații suplimentare).
- *Ingineria caracteristicilor*: Am creat car_age, mileage_per_year, engine_volume_liters, is_newer_car, is_high_mileage și brand_model pentru a surprinde mai bine deprecierea în timp și uzura.

## 3. Cum se rulează proiectul
1. Instalează dependențele:
   
   pip install -r requirements.txt
   
2. Rulează comparația modelelor (care salvează automat cel mai bun model în models/car_price_model.joblib):
   
   python src/model_comparison.py
   
3. Evaluează modelul final și vezi exemplele de predicții:
   
   python src/model_evaluation.py
   

## 4. Modele testate și rezultate
Toate modelele au fost antrenate și evaluate pe același set de date (80% train / 20% test):

| Model | MAE ($) | RMSE ($) | R² |
| :--- | :---: | :---: | :---: |
| *Random Forest Regressor* | *1049.26* | *2276.82* | *0.9176* |
| Decision Tree Regressor | 1324.13 | 3098.59 | 0.8474 |
| Gradient Boosting Regressor | 1600.22 | 2899.15 | 0.8664 |
| Linear Regression | 2989.29 | 3965.69 | 0.7502 |

## 5. Exemple de predicții pe setul de test

| Preț real ($) | Preț estimat ($) | Eroare ($) |
| :---: | :---: | :---: |
| 2550 | 3141.90 | 591.90 |
| 5350 | 4201.66 | 1148.34 |
| 16000 | 18455.52 | 2455.52 |
| 25000 | 18538.60 | 6461.40 |
| 12100 | 9005.82 | 3094.18 |

*Exemplu suplimentar (Volkswagen Golf 2014, diesel, 1.6L, 180.000 km)*:
- Preț estimat de model: *12404.16 USD*

## 6. Modelul ales și interpretarea rezultatelor
Am ales *Random Forest Regressor* deoarece a obținut cea mai mică eroare medie absolută (*MAE = 1049.26 USD*) și cel mai mare scor *$R^2$ (0.9176)*, explicând peste 91.7% din variația prețului mașinilor și captând eficient relațiile non-liniare dintre vechimea mașinii, kilometraj și marcă.