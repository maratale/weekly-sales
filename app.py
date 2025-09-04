import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
from datetime import timedelta
from typing import Optional

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# =========================
# Helpers
# =========================

def create_weekly_series(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    category_col: Optional[str] = None,
    category_value: Optional[str] = None
) -> pd.Series:
    """Return weekly-summed Series (DatetimeIndex) for the target column.
    If category filtering is provided, subset first.
    """
    data = df.copy()
    if category_col and category_value:
        data = data[data[category_col] == category_value]
    data[date_col] = pd.to_datetime(data[date_col])
    data = data.sort_values(date_col).set_index(date_col)
    weekly = data[target_col].resample('W').sum().astype(float)
    weekly = weekly.loc[~weekly.index.duplicated(keep='last')]
    return weekly


def create_lag_features(series: pd.Series, n_lags: int = 12) -> pd.DataFrame:
    df = pd.DataFrame({"y": series})
    for lag in range(1, n_lags + 1):
        df[f"lag_{lag}"] = df["y"].shift(lag)
    return df.dropna()


def iterative_forecast_rf(model: RandomForestRegressor, history: pd.Series, steps: int, n_lags: int) -> pd.Series:
    """Iterative (recursive) forecast for tree models using last n_lags values.
    Returns a pd.Series indexed by future weeks.
    """
    hist = history.copy().astype(float)
    future_index = []
    preds = []
    last_date = hist.index[-1]
    for i in range(steps):
        # Construct feature vector from last n_lags points
        recent_vals = hist.iloc[-n_lags:][::-1].values  # y_{t-1}, y_{t-2}, ...
        if len(recent_vals) < n_lags:
            # pad with zeros if history is too short (edge case)
            recent_vals = np.pad(recent_vals, (0, n_lags - len(recent_vals)))
        X_feat = recent_vals.reshape(1, -1)
        y_hat = model.predict(X_feat)[0]
        # append to history for next step
        next_date = last_date + timedelta(weeks=1)
        last_date = next_date
        hist.loc[next_date] = y_hat
        future_index.append(next_date)
        preds.append(y_hat)
    return pd.Series(preds, index=pd.to_datetime(future_index))


def download_csv(df: pd.DataFrame, filename: str, label: str):
    csv = df.to_csv(index=True).encode('utf-8')
    st.download_button(label=label, data=csv, file_name=filename, mime='text/csv')


# =========================
# Streamlit UI
# =========================

st.set_page_config(page_title="Weekly Sales Forecast (Random Forest)", layout="wide")
st.title("📈 Weekly Sales Forecast — Random Forest")

st.markdown(
    """
    Этот апп строит прогноз недельных продаж на основе **RandomForestRegressor**.
    Шаги: загрузка данных → агрегация по неделям (сумма) → генерация лагов → обучение → прогноз.
    """
)

with st.sidebar:
    st.header("⚙️ Настройки")
    uploaded = st.file_uploader("Загрузите CSV", type=["csv"])  # Ожидаем столбцы с датой и продажами
    st.caption("CSV должен содержать как минимум столбцы с датой и целевой величиной продаж.")

    date_col = st.text_input("Название столбца с датой", value="Order Date")
    target_col = st.text_input("Название целевого столбца (продажи)", value="Sales")

    use_category = st.checkbox("Фильтровать по категории")
    if use_category:
        category_col = st.text_input("Столбец категории", value="Category")
        category_value = st.text_input("Значение категории", value="Furniture")
    else:
        category_col = None
        category_value = None

    st.divider()
    n_lags = st.slider("Количество лагов (недель)", min_value=4, max_value=52, value=12, step=1)
    test_size = st.slider("Доля теста (по времени)", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
    n_estimators = st.slider("n_estimators", min_value=100, max_value=1000, value=400, step=50)
    max_depth = st.slider("max_depth (0 = None)", min_value=0, max_value=30, value=10, step=1)
    choice = st.selectbox("max_features", ["all (1.0)", "sqrt", "log2"])
    if choice.startswith("all"):
        max_features_rf = 1.0
    else:
        max_features_rf = choice
    forecast_weeks = st.slider("Горизонт прогноза (недель)", min_value=4, max_value=52, value=26, step=1)

    st.divider()
    run_btn = st.button("🚀 Обучить и спрогнозировать")

# Sample data fallback
if uploaded is not None:
    df = pd.read_csv(uploaded)
else:
    st.info("Не загружен CSV — используем синтетические данные (пример)")
    rng = pd.date_range("2020-01-05", periods=220, freq="W")
    np.random.seed(42)
    base = 500 + 50*np.sin(2*np.pi*np.arange(len(rng))/52)
    noise = np.random.normal(0, 30, size=len(rng))
    sales = np.maximum(0, base + noise)
    df = pd.DataFrame({"Order Date": rng, "Sales": sales, "Category": "Furniture"})

# Build weekly series
try:
    weekly = create_weekly_series(df, date_col=date_col, target_col=target_col,
                                  category_col=category_col, category_value=category_value)
except Exception as e:
    st.error(f"Ошибка при подготовке недельного ряда: {e}")
    st.stop()

st.subheader("📅 Недельный ряд (сумма)")
st.line_chart(weekly, height=250)

# Features
data_ml = create_lag_features(weekly, n_lags=n_lags)
X = data_ml.drop(columns=["y"])  # lag features
y = data_ml["y"]

# Time-based split (no shuffle)
split_idx = int(len(X) * (1 - test_size))
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

# Model
rf = RandomForestRegressor(
    n_estimators=n_estimators,
    max_depth=None if max_depth == 0 else max_depth,
    max_features=max_features_rf,
    random_state=42,
    n_jobs=-1,
)

if run_btn:
    rf.fit(X_train, y_train)

    # In-sample predictions (test period)
    y_pred = rf.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    c1, c2, c3 = st.columns(3)
    c1.metric("MAE (test)", f"{mae:,.2f}")
    c2.metric("R² (test)", f"{r2:,.3f}")
    c3.metric("Train size / Test size", f"{len(X_train)} / {len(X_test)}")

    # Plot actual vs predicted on test
    pred_series = pd.Series(y_pred, index=y_test.index)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y_train.index, y_train.values, label="Train", alpha=0.6)
    ax.plot(y_test.index, y_test.values, label="Test - Real", linewidth=2)
    ax.plot(pred_series.index, pred_series.values, label="Test - Pred", linestyle='--')
    ax.set_title("Фактические vs прогноз (тестовый период)")
    ax.legend(); ax.grid(True)
    st.pyplot(fig)

    # Feature importance
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    st.subheader("📊 Важность признаков (лаги)")
    st.bar_chart(importances)

    # Iterative forecast into the future using last known history
    st.subheader("🔮 Прогноз на будущие недели")
    model_for_fc = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=None if max_depth == 0 else max_depth,
        max_features=max_features_rf,
        random_state=42,
        n_jobs=-1,
    )
    # Train on the full data_ml to use all history for forecast
    model_for_fc.fit(X, y)
    forecast = iterative_forecast_rf(model_for_fc, weekly, steps=forecast_weeks, n_lags=n_lags)

    fc_df = pd.DataFrame({"forecast": forecast})
    st.line_chart(pd.concat([weekly.tail(26), fc_df["forecast"]], axis=0))

    st.dataframe(fc_df.tail(10))
    download_csv(fc_df, filename="forecast_random_forest.csv", label="⬇️ Скачать прогноз (CSV)")

else:
    st.warning("Нажмите кнопку \"Обучить и спрогнозировать\" в сайдбаре")