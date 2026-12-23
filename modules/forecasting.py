
import pandas as pd
import numpy as np

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from sklearn.metrics import mean_absolute_error, mean_squared_error

import warnings
warnings.filterwarnings("ignore")


# --------------------------------------------------
# 1. PREPARE MONTHLY DATA
# --------------------------------------------------

def prepare_monthly_series(df, target):

    if "Order_Date" not in df.columns:
        raise ValueError("Dataset must contain Order_Date column.")

    if target not in df.columns:
        raise ValueError(f"{target} column is missing from the dataset.")

    data = df.copy()

    data["Order_Date"] = pd.to_datetime(
        data["Order_Date"],
        errors="coerce"
    )

    data[target] = pd.to_numeric(
        data[target],
        errors="coerce"
    )

    data = data.dropna(subset=["Order_Date", target])

    if data.empty:
        raise ValueError("No valid date and numeric values found.")

    # Convert daily transactions into monthly totals
    monthly_data = data.groupby(
        data["Order_Date"].dt.to_period("M")
    )[target].sum()

    # Fill missing months with zero
    monthly_data.index = monthly_data.index.to_timestamp()

    full_range = pd.date_range(
        start=monthly_data.index.min(),
        end=monthly_data.index.max(),
        freq="MS"
    )

    monthly_data = monthly_data.reindex(
        full_range,
        fill_value=0
    )

    monthly_data.index.name = "Date"

    if len(monthly_data) < 24:
        raise ValueError(
            "At least 24 months of data are required for this "
            "ARIMA, SARIMA and Prophet comparison."
        )

    return monthly_data.astype(float)


# --------------------------------------------------
# 2. CALCULATE MODEL ACCURACY
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    # Avoid division by zero in MAPE
    nonzero = actual != 0

    if np.any(nonzero):
        mape = np.mean(
            np.abs(
                (actual[nonzero] - predicted[nonzero])
                / actual[nonzero]
            )
        ) * 100
    else:
        mape = np.nan

    return {
        "MAE": round(float(mae), 2),
        "RMSE": round(float(rmse), 2),
        "MAPE": round(float(mape), 2) if np.isfinite(mape) else None
    }


# --------------------------------------------------
# 3. TRAIN AND TEST ARIMA
# --------------------------------------------------

def run_arima(train, test):

    model = ARIMA(
        train,
        order=(1, 1, 1)
    )

    fitted_model = model.fit()

    predictions = fitted_model.forecast(
        steps=len(test)
    )

    predictions = np.asarray(predictions, dtype=float)

    return predictions


# --------------------------------------------------
# 4. TRAIN AND TEST SARIMA
# --------------------------------------------------

def run_sarima(train, test):

    model = SARIMAX(
        train,
        order=(1, 1, 1),
        seasonal_order=(1, 0, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted_model = model.fit(disp=False)

    predictions = fitted_model.get_forecast(
        steps=len(test)
    ).predicted_mean

    predictions = np.asarray(predictions, dtype=float)

    return predictions


# --------------------------------------------------
# 5. TRAIN AND TEST PROPHET
# --------------------------------------------------

def run_prophet(train, test):

    try:
        from prophet import Prophet
    except ImportError:
        raise ImportError(
            "Prophet is not installed. Run: pip install prophet"
        )

    train_df = pd.DataFrame({
        "ds": train.index,
        "y": train.values
    })

    test_df = pd.DataFrame({
        "ds": test.index
    })

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False
    )

    model.fit(train_df)

    forecast = model.predict(test_df)

    predictions = forecast["yhat"].values

    return predictions


# --------------------------------------------------
# 6. TRAIN ALL MODELS AND COMPARE
# --------------------------------------------------

def run_forecasting(df, target="Sales", horizon=3):

    if target not in ["Sales", "Profit"]:
        raise ValueError("Target must be Sales or Profit.")

    if not isinstance(horizon, int) or not 1 <= horizon <= 12:
        raise ValueError("Forecast horizon must be between 1 and 12.")

    # Prepare monthly time series
    monthly_series = prepare_monthly_series(
        df,
        target
    )

    # Chronological train-test split
    test_size = max(
        3,
        int(len(monthly_series) * 0.20)
    )

    train = monthly_series.iloc[:-test_size]
    test = monthly_series.iloc[-test_size:]

    if len(train) < 18:
        raise ValueError(
            "Not enough training months. Please provide more historical data."
        )

    models = {
        "ARIMA": run_arima,
        "SARIMA": run_sarima,
        "Prophet": run_prophet
    }

    metrics = []
    successful_models = {}

    # Evaluate each forecasting model
    for model_name, model_function in models.items():

        try:
            predictions = model_function(
                train,
                test
            )

            if not np.all(np.isfinite(predictions)):
                raise ValueError("Model returned invalid predictions.")

            accuracy = calculate_metrics(
                test.values,
                predictions
            )

            metrics.append({
                "model": model_name,
                "MAE": accuracy["MAE"],
                "RMSE": accuracy["RMSE"],
                "MAPE": accuracy["MAPE"],
                "status": "Successful"
            })

            successful_models[model_name] = model_function

        except Exception as e:

            metrics.append({
                "model": model_name,
                "MAE": None,
                "RMSE": None,
                "MAPE": None,
                "status": "Failed: " + str(e)[:150]
            })

    # Check whether at least one model worked
    if not successful_models:
        raise ValueError(
            "All forecasting models failed. Check your data and installed libraries."
        )

    # Select model with lowest RMSE
    successful_metrics = [
        row for row in metrics
        if row["status"] == "Successful"
    ]

    best_result = min(
        successful_metrics,
        key=lambda x: x["RMSE"]
    )

    best_model = best_result["model"]

    # --------------------------------------------------
    # 7. TRAIN BEST MODEL USING COMPLETE DATA
    # --------------------------------------------------

    future_dates = pd.date_range(
        start=monthly_series.index[-1] + pd.offsets.MonthBegin(1),
        periods=horizon,
        freq="MS"
    )

    best_function = successful_models[best_model]

    if best_model == "ARIMA":

        final_model = ARIMA(
            monthly_series,
            order=(1, 1, 1)
        ).fit()

        future_values = final_model.forecast(
            steps=horizon
        )

    elif best_model == "SARIMA":

        final_model = SARIMAX(
            monthly_series,
            order=(1, 1, 1),
            seasonal_order=(1, 0, 1, 12),
            enforce_stationarity=False,
            enforce_invertibility=False
        ).fit(disp=False)

        future_values = final_model.get_forecast(
            steps=horizon
        ).predicted_mean

    else:

        from prophet import Prophet

        full_data = pd.DataFrame({
            "ds": monthly_series.index,
            "y": monthly_series.values
        })

        final_model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False
        )

        final_model.fit(full_data)

        future_df = pd.DataFrame({
            "ds": future_dates
        })

        future_prediction = final_model.predict(
            future_df
        )

        future_values = future_prediction["yhat"].values

    # --------------------------------------------------
    # 8. CREATE FORECAST DATAFRAME
    # --------------------------------------------------

    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Forecast": np.asarray(future_values, dtype=float)
    })

    forecast_df["Forecast"] = forecast_df["Forecast"].round(2)

    # Return results to Flask
    return {
        "monthly_series": monthly_series,
        "metrics": metrics,
        "best_model": best_model,
        "forecast": forecast_df
    }
