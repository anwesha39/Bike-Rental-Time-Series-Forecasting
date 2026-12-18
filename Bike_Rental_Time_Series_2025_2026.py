# ==========================================================
# PROJECT: BIKE RENTAL DEMAND ANALYSIS AND FORECASTING
# Run this file in VS Code.
# Keep hour_dataset_2025_2026.csv in the same folder.
#
# Install these libraries once in the VS Code terminal:
# pip install pandas matplotlib statsmodels
# ==========================================================

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from statsmodels.tsa.stattools import adfuller

# ----------------------------------------------------------
# STEP 1: LOAD AND PREPARE THE DATA
# ----------------------------------------------------------

folder = Path(__file__).resolve().parent
data_file = folder / "hour_dataset_2025_2026.csv"

if not data_file.exists():
    print("ERROR: hour_dataset_2025_2026.csv was not found.")
    print("Place the CSV file in this folder:", folder)
    raise SystemExit

df = pd.read_csv(data_file)

print("FIRST FIVE ROWS")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())

# Keep only the columns needed for this project
df = df[["dteday", "hr", "cnt"]].copy()
df = df.drop_duplicates()
df["dteday"] = pd.to_datetime(df["dteday"], errors="coerce")
df["cnt"] = pd.to_numeric(df["cnt"], errors="coerce")
df = df.dropna(subset=["dteday", "cnt"])

# Add hourly rentals to get total rentals for each day
daily_data = df.groupby("dteday")["cnt"].sum().sort_index()
daily_data.name = "Daily Rentals"

print("\nDAILY DATA")
print(daily_data.head())
print("Number of daily records:", len(daily_data))
print("Date range:", daily_data.index.min().date(), "to", daily_data.index.max().date())
print("Total rentals:", int(daily_data.sum()))
print("Average daily rentals:", round(daily_data.mean(), 2))

plt.figure(figsize=(12, 4))
plt.plot(daily_data.index, daily_data.values)
plt.title("Daily Bike Rental Demand (2025–2026 date labels)")
plt.xlabel("Date")
plt.ylabel("Number of Rentals")
plt.grid(True)
plt.tight_layout()
plt.show()

# ----------------------------------------------------------
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ----------------------------------------------------------

print("\nEDA SUMMARY")
print("Mean:", round(daily_data.mean(), 2))
print("Median:", round(daily_data.median(), 2))
print("Maximum:", int(daily_data.max()))
print("Minimum:", int(daily_data.min()))

# Trend using 30-day average
rolling_mean = daily_data.rolling(30).mean()

plt.figure(figsize=(12, 4))
plt.plot(daily_data.index, daily_data, label="Daily Rentals", alpha=0.5)
plt.plot(daily_data.index, rolling_mean, label="30-Day Average")
plt.title("Trend Analysis")
plt.xlabel("Date")
plt.ylabel("Rentals")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Monthly average
monthly_average = daily_data.groupby(daily_data.index.month).mean()

plt.figure(figsize=(10, 4))
plt.bar(monthly_average.index, monthly_average.values)
plt.title("Average Rentals by Month")
plt.xlabel("Month Number")
plt.ylabel("Average Rentals")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

print("\nAverage rentals by month:")
print(monthly_average.round(2))

# Weekday average
weekday_average = daily_data.groupby(daily_data.index.dayofweek).mean()
weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

plt.figure(figsize=(9, 4))
plt.bar(weekday_names, weekday_average.reindex(range(7)).values)
plt.title("Average Rentals by Weekday")
plt.xlabel("Day")
plt.ylabel("Average Rentals")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# ----------------------------------------------------------
# STEP 3: SMOOTHING METHODS
# ----------------------------------------------------------

values = daily_data.astype(float).tolist()

# Simple Moving Average
def simple_moving_average(data, window):
    answer = []
    for i in range(len(data)):
        if i < window - 1:
            answer.append(float("nan"))
        else:
            answer.append(sum(data[i-window+1:i+1]) / window)
    return answer

# Weighted Moving Average
def weighted_moving_average(data, weights):
    answer = []
    size = len(weights)
    for i in range(len(data)):
        if i < size - 1:
            answer.append(float("nan"))
        else:
            recent_values = data[i-size+1:i+1]
            total = sum(recent_values[j] * weights[j] for j in range(size))
            answer.append(total / sum(weights))
    return answer

# Simple Exponential Smoothing
def simple_exponential_smoothing(data, alpha):
    answer = [data[0]]
    for i in range(1, len(data)):
        new_value = alpha * data[i] + (1 - alpha) * answer[-1]
        answer.append(new_value)
    return answer

sma_line = simple_moving_average(values, 7)
wma_line = weighted_moving_average(values, [1, 2, 3, 4, 5, 6, 7])
ses_line = simple_exponential_smoothing(values, 0.3)

plt.figure(figsize=(12, 4))
plt.plot(daily_data.index, values, label="Actual", alpha=0.4)
plt.plot(daily_data.index, sma_line, label="7-Day SMA")
plt.plot(daily_data.index, wma_line, label="7-Day WMA")
plt.plot(daily_data.index, ses_line, label="SES")
plt.title("Smoothing Techniques")
plt.xlabel("Date")
plt.ylabel("Rentals")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ----------------------------------------------------------
# STEP 4: STATIONARITY CHECK (ROLLING STATISTICS + ADF TEST)
# ----------------------------------------------------------

# First difference = today's rentals - yesterday's rentals
first_difference = daily_data.diff().dropna()

print("\nADF TEST: ORIGINAL DAILY DATA")
print("=" * 45)
adf_original = adfuller(daily_data.dropna(), autolag="AIC")
print("ADF Statistic:", round(adf_original[0], 4))
print("P-value:", round(adf_original[1], 4))
print("5% Critical Value:", round(adf_original[4]["5%"], 4))

if adf_original[1] < 0.05:
    print("Conclusion: Original data is stationary (reject H0).")
else:
    print("Conclusion: Original data is non-stationary (cannot reject H0).")

print("\nADF TEST: AFTER FIRST DIFFERENCING")
print("=" * 45)
adf_difference = adfuller(first_difference, autolag="AIC")
print("ADF Statistic:", round(adf_difference[0], 4))
print("P-value:", round(adf_difference[1], 4))
print("5% Critical Value:", round(adf_difference[4]["5%"], 4))

if adf_difference[1] < 0.05:
    print("Conclusion: Differenced data is stationary (reject H0).")
else:
    print("Conclusion: Differenced data is non-stationary (cannot reject H0).")

# Rolling mean and standard deviation
rolling_mean = daily_data.rolling(window=30).mean()
rolling_std = daily_data.rolling(window=30).std()

plt.figure(figsize=(12, 4))
plt.plot(daily_data.index, daily_data.values, label="Original Daily Rentals", alpha=0.5)
plt.plot(rolling_mean.index, rolling_mean.values, label="30-Day Rolling Mean")
plt.plot(rolling_std.index, rolling_std.values, label="30-Day Rolling Std")
plt.title("Stationarity Check: Original Data")
plt.xlabel("Date")
plt.ylabel("Bike Rentals")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 4))
plt.plot(first_difference.index, first_difference.values, label="First Difference")
plt.title("Daily Rentals After First Differencing")
plt.xlabel("Date")
plt.ylabel("Change in Rentals")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nROLLING STATISTICS SUMMARY")
print("Original rolling mean:", round(rolling_mean.mean(), 2))
print("Differenced rolling mean:", round(first_difference.rolling(30).mean().mean(), 2))
print("Original rolling standard deviation:", round(rolling_std.mean(), 2))
print("Differenced rolling standard deviation:", round(first_difference.rolling(30).std().mean(), 2))
print("\nADF null hypothesis (H0): The series has a unit root (is non-stationary).")
print("At the 5% level, p-value below 0.05 means we reject H0.")

# ----------------------------------------------------------
# COMMON TRAIN AND TEST DATA (CHRONOLOGICAL 80/20 SPLIT)
# ----------------------------------------------------------

split = int(len(values) * 0.8)
train = values[:split]
test = values[split:]
test_dates = daily_data.index[split:]

print("\nTraining records:", len(train))
print("Testing records:", len(test))

# ----------------------------------------------------------
# STEP 5: SIMPLE FORECASTING MODELS
# ----------------------------------------------------------

# Model 1: Simple Moving Average forecast
def forecast_sma(data, periods, window=7):
    prediction = sum(data[-window:]) / window
    return [prediction] * periods

# Model 2: Weighted Moving Average forecast
def forecast_wma(data, periods, weights):
    recent = data[-len(weights):]
    prediction = sum(recent[i] * weights[i] for i in range(len(weights))) / sum(weights)
    return [prediction] * periods

# Model 3: Simple Exponential Smoothing forecast
def forecast_ses(data, periods, alpha=0.3):
    level = data[0]
    for value in data[1:]:
        level = alpha * value + (1 - alpha) * level
    return [level] * periods

# Model 4: Holt's Linear Trend forecast
def forecast_holt(data, periods, alpha=0.3, beta=0.1):
    level = sum(data[:7]) / 7
    next_average = sum(data[7:14]) / 7
    trend = (next_average - level) / 7

    for value in data[7:]:
        old_level = level
        level = alpha * value + (1 - alpha) * (level + trend)
        trend = beta * (level - old_level) + (1 - beta) * trend

    return [max(0, level + h * trend) for h in range(1, periods + 1)]

# Model 5: Holt-Winters Additive forecast (weekly seasonality)
def forecast_holt_winters(data, periods, alpha=0.3, beta=0.1,
                          gamma=0.2, season_length=7):
    m = season_length
    level = sum(data[:m]) / m
    second_average = sum(data[m:2*m]) / m
    trend = (second_average - level) / m
    seasonal = [data[i] - level for i in range(m)]

    for t in range(m, len(data)):
        old_level = level
        old_trend = trend
        season_index = t % m
        old_season = seasonal[season_index]

        level = alpha * (data[t] - old_season) + (1 - alpha) * (old_level + old_trend)
        trend = beta * (level - old_level) + (1 - beta) * old_trend
        seasonal[season_index] = gamma * (data[t] - old_level) + (1 - gamma) * old_season

    answer = []
    for h in range(1, periods + 1):
        season_index = (len(data) + h - 1) % m
        value = level + h * trend + seasonal[season_index]
        answer.append(max(0, value))
    return answer

# Create test predictions for all five models
predictions = {
    "SMA": forecast_sma(train, len(test)),
    "WMA": forecast_wma(train, len(test), [1, 2, 3, 4, 5, 6, 7]),
    "SES": forecast_ses(train, len(test)),
    "Holt": forecast_holt(train, len(test)),
    "Holt-Winters": forecast_holt_winters(train, len(test))
}

print("\nFirst five predictions:")
for name, values_predicted in predictions.items():
    print(name, [round(x, 2) for x in values_predicted[:5]])

# ----------------------------------------------------------
# STEP 6: MODEL EVALUATION
# ----------------------------------------------------------

def calculate_mae(actual, predicted):
    return sum(abs(actual[i] - predicted[i]) for i in range(len(actual))) / len(actual)

def calculate_mse(actual, predicted):
    return sum((actual[i] - predicted[i]) ** 2 for i in range(len(actual))) / len(actual)

def calculate_rmse(actual, predicted):
    return calculate_mse(actual, predicted) ** 0.5

def calculate_mape(actual, predicted):
    errors = []
    for i in range(len(actual)):
        if actual[i] != 0:
            errors.append(abs((actual[i] - predicted[i]) / actual[i]))
    return sum(errors) / len(errors) * 100 if errors else 0

def calculate_wape(actual, predicted):
    total_actual = sum(abs(x) for x in actual)
    if total_actual == 0:
        return 0
    return sum(abs(actual[i] - predicted[i]) for i in range(len(actual))) / total_actual * 100

def calculate_smape(actual, predicted):
    errors = []
    for i in range(len(actual)):
        denominator = abs(actual[i]) + abs(predicted[i])
        if denominator != 0:
            errors.append(2 * abs(actual[i] - predicted[i]) / denominator)
    return sum(errors) / len(errors) * 100 if errors else 0

# Seasonal Naive model: repeats the last 7 training days
def forecast_seasonal_naive(data, periods, season_length=7):
    last_week = data[-season_length:]
    return [last_week[i % season_length] for i in range(periods)]

predictions["Seasonal Naive"] = forecast_seasonal_naive(train, len(test))

results = []
for name, predicted in predictions.items():
    results.append({
        "Model": name,
        "MAE": calculate_mae(test, predicted),
        "MSE": calculate_mse(test, predicted),
        "RMSE": calculate_rmse(test, predicted),
        "MAPE (%)": calculate_mape(test, predicted),
        "WAPE (%)": calculate_wape(test, predicted),
        "sMAPE (%)": calculate_smape(test, predicted)
    })

results_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)

print("\nMODEL COMPARISON (LOWER VALUES ARE BETTER)")
print(results_df.round(2).to_string(index=False))

# Select the best model using RMSE on the test period
best_model = results_df.iloc[0]["Model"]
print("\nBest model based on lowest test RMSE:", best_model)

best_predictions = predictions[best_model]

plt.figure(figsize=(12, 4))
plt.plot(test_dates, test, label="Actual rentals")
plt.plot(test_dates, best_predictions, label="Best model: " + best_model)
plt.title("Actual vs Predicted Bike Rentals")
plt.xlabel("Date")
plt.ylabel("Rentals")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nEVALUATION NOTE:")
print("MAPE can become very high when actual daily rentals are small.")
print("Use MAE, RMSE and WAPE together when explaining model performance.")

# ----------------------------------------------------------
# STEP 7: FORECAST THE NEXT 30 DAYS
# ----------------------------------------------------------

forecast_days = 30

# Weekly Seasonal Naive method repeats the latest 7-day pattern
future = forecast_seasonal_naive(values, forecast_days)

future_dates = pd.date_range(
    start=daily_data.index[-1] + pd.Timedelta(days=1),
    periods=forecast_days
)

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted Rentals": [round(max(0, value)) for value in future]
})

print("\nNEXT 30 DAYS FORECAST (WEEKLY SEASONAL NAIVE)")
print(forecast_df.to_string(index=False))

plt.figure(figsize=(12, 4))
plt.plot(daily_data.index[-60:], daily_data.values[-60:], label="Last 60 days")
plt.plot(future_dates, future, label="Next 30 days forecast", linestyle="--", marker="o")
plt.title("30-Day Bike Rental Forecast")
plt.xlabel("Date")
plt.ylabel("Rentals")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ----------------------------------------------------------
# STEP 8: SAVE RESULTS AND CREATE PROJECT CONCLUSION
# ----------------------------------------------------------

results_df.to_csv(folder / "Bike_Rental_Model_Comparison.csv", index=False)
forecast_df.to_csv(folder / "Bike_Rental_Future_Forecast.csv", index=False)

test_results = pd.DataFrame({
    "Date": test_dates,
    "Actual Rentals": test,
    "Predicted Rentals": best_predictions
})
test_results.to_csv(folder / "Bike_Rental_Test_Predictions.csv", index=False)

report = f"""BIKE RENTAL DEMAND ANALYSIS AND FORECASTING

NOTE ABOUT THE DATES
The dataset's original date labels were shifted to 2025-2026.
The rental observations remain historical values; they are not actual
bike rental observations collected during 2025 or 2026.

1. DATASET SUMMARY
Hourly records after cleaning: {len(df)}
Daily records: {len(daily_data)}
Date range: {daily_data.index.min().date()} to {daily_data.index.max().date()}
Total bike rentals: {int(daily_data.sum())}
Average daily rentals: {daily_data.mean():.2f}
Missing values after cleaning: {int(df.isnull().sum().sum())}

2. STATIONARITY
Original ADF p-value: {adf_original[1]:.6f}
Differenced ADF p-value: {adf_difference[1]:.6f}
Conclusion: """ + (
    "The original series is non-stationary, while the first-differenced series is stationary at the 5% level."
    if adf_original[1] >= 0.05 and adf_difference[1] < 0.05
    else "Use the ADF p-values above to determine stationarity at the 5% level."
) + f"""

3. MODEL EVALUATION
The models were compared on the final 20% of the time-ordered data.
Best model by test RMSE: {best_model}
MAE: {results_df.iloc[0]['MAE']:.2f}
RMSE: {results_df.iloc[0]['RMSE']:.2f}
WAPE: {results_df.iloc[0]['WAPE (%)']:.2f}%
MAPE: {results_df.iloc[0]['MAPE (%)']:.2f}%

4. FUTURE FORECAST
The next 30 days were forecast using the weekly seasonal naive method.
This method repeats the most recent 7-day rental pattern. It is a simple
baseline and assumes the recent weekly pattern continues. It does not
account for future weather, holidays, events or other external factors.

5. CONCLUSION
The dataset contains daily and weekly patterns in bike rental demand.
The ADF test is used to assess stationarity, and first differencing is
applied to reduce non-stationarity where required. Several forecasting
methods were compared using MAE, RMSE, MAPE and WAPE. The model with the
lowest test RMSE is reported above. The 30-day forecast is a simple
weekly-pattern baseline, so it should be treated as an estimate rather
than a guarantee of future demand.
"""

with open(folder / "Bike_Rental_Project_Conclusion.txt", "w", encoding="utf-8") as file:
    file.write(report)

print("\nPROJECT COMPLETED")
print("Best model by test RMSE:", best_model)
print("Forecast method: Weekly Seasonal Naive")
print("Saved: Bike_Rental_Model_Comparison.csv")
print("Saved: Bike_Rental_Future_Forecast.csv")
print("Saved: Bike_Rental_Test_Predictions.csv")
print("Saved: Bike_Rental_Project_Conclusion.txt")
print("Note: Dates are shifted labels; rental counts remain historical.")
