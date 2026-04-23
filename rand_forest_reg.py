import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# 1. Ładowanie i przygotowanie danych
teams = pd.read_csv("teams.csv")
teams = teams[["team", "country", "year", "athletes", "age", "prev_medals", "medals"]]
teams = teams.dropna()

# 2. Podział na zbiór treningowy i testowy
train = teams[teams["year"] < 2012].copy()
test = teams[teams["year"] >= 2012].copy()

predictors = ["athletes", "prev_medals"]
target = "medals"

# --- MODEL 1: REGRESJA LINIOWA ---
reg = LinearRegression()
reg.fit(train[predictors], train[target])
predictions = reg.predict(test[predictors])

test["predictions"] = predictions
test.loc[test["predictions"] < 0, "predictions"] = 0
test["predictions"] = test["predictions"].round()

error = mean_absolute_error(test["medals"], test["predictions"])

# --- MODEL 2: RANDOM FOREST ---
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(train[predictors], train[target])
rf_preds = rf_model.predict(test[predictors])

test["rf_predictions"] = rf_preds
test.loc[test["rf_predictions"] < 0, "rf_predictions"] = 0
test["rf_predictions"] = test["rf_predictions"].round()

rf_error = mean_absolute_error(test["medals"], test["rf_predictions"])

# --- WYŚWIETLANIE WYNIKÓW ---
print("-" * 30)
print(f"Błąd MAE (Regresja Liniowa): {error:.4f}")
print(f"Błąd MAE (Random Forest):    {rf_error:.4f}")
print("-" * 30)

# Porównanie dla wybranych krajów
countries = ["USA", "POL", "GER", "CHN", "IND"]
comparison = test[test["team"].isin(countries)][["team", "year", "medals", "predictions", "rf_predictions"]]
print("Porównanie predykcji:")
print(comparison)