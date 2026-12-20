import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Page setup
st.set_page_config(page_title="Bike Rental Demand Predictor", page_icon="🚲", layout="centered")

# Load data & train model (cached for fast performance)
@st.cache_resource
def load_and_train():
    df = pd.read_csv('bike_sharing_cleaned.csv')
    X = df.drop(columns=['cnt'])
    y = df['cnt']
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model, X.columns.tolist()

model, feature_columns = load_and_train()

# Application UI Header
st.title("🚲 Bike Rental Demand Prediction App")
st.write("Enter weather and time conditions below to predict hourly bike rental demand.")

# User Inputs organized in two columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("🕒 Time & Calendar")
    yr = st.selectbox("Year", options=[0, 1], format_func=lambda x: "2011 (0)" if x == 0 else "2012 (1)", index=1)
    season = st.selectbox("Season", options=[1, 2, 3, 4], format_func=lambda x: {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}[x], index=2)
    mnth = st.slider("Month", 1, 12, 7)
    day = st.slider("Day of Month", 1, 31, 15)
    hr = st.slider("Hour of Day (0–23)", 0, 23, 17)
    weekday = st.selectbox("Day of Week", options=list(range(7)), format_func=lambda x: ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"][x], index=2)
    holiday = st.checkbox("Public Holiday?", value=False)
    workingday = st.checkbox("Working Day?", value=True)

with col2:
    st.subheader("🌤️ Weather Conditions")
    weathersit = st.selectbox(
        "Weather Situation",
        options=[1, 2, 3, 4],
        format_func=lambda x: {
            1: "Clear / Partly Cloudy",
            2: "Mist / Cloudy",
            3: "Light Snow / Rain",
            4: "Heavy Rain / Snow"
        }[x]
    )
    temp_c = st.slider("Temperature (°C)", 0.0, 41.0, 26.0)
    atemp_c = st.slider("Feels-Like Temperature (°C)", 0.0, 50.0, 28.0)
    hum_pct = st.slider("Humidity (%)", 0, 100, 50)
    wind_kmh = st.slider("Wind Speed (km/h)", 0.0, 67.0, 12.0)

# Normalize weather inputs to match UCI dataset scale (0 to 1)
temp = temp_c / 41.0
atemp = atemp_c / 50.0
hum = hum_pct / 100.0
windspeed = wind_kmh / 67.0

# Prepare input row matching exact training columns
input_data = {
    'yr': yr,
    'mnth': mnth,
    'hr': hr,
    'holiday': int(holiday),
    'weekday': weekday,
    'workingday': int(workingday),
    'temp': temp,
    'atemp': atemp,
    'hum': hum,
    'windspeed': windspeed,
    'day': day,
    'season_2': 1 if season == 2 else 0,
    'season_3': 1 if season == 3 else 0,
    'season_4': 1 if season == 4 else 0,
    'weathersit_2': 1 if weathersit == 2 else 0,
    'weathersit_3': 1 if weathersit == 3 else 0,
    'weathersit_4': 1 if weathersit == 4 else 0,
}

input_df = pd.DataFrame([input_data])[feature_columns]

# Prediction Button & Output
st.divider()
if st.button("Predict Bike Demand", type="primary", use_container_width=True):
    prediction = model.predict(input_df)[0]
    predicted_bikes = max(0, round(prediction))  # Prevent negative rental counts

    st.success(f"### Estimated Hourly Demand: **{predicted_bikes} bikes**")
    with st.expander("View Processed Model Input Features"):
        st.dataframe(input_df)
