# 🚲 Bike Rental Demand Prediction

🔗 **Live Deployed App:https://bike-rental-demand-prediction-98e724mwybawxfquatagtf.streamlit.app

## 1. Problem Statement
Predict hourly bike rental demand (`cnt`) based on weather conditions, seasonal patterns, and calendar/time features to help bike-sharing operators optimize fleet distribution.

## 2. Dataset
- **Source:** UCI Machine Learning Repository (Capital Bikeshare System, Washington D.C.)
- **Records & Features:** 17,379 hourly records across 17 attributes (`season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`, and target `cnt`).

## 3. Data Preprocessing
- Verified zero missing values and zero duplicate records.
- Removed `instant` (index) and `casual`/`registered` (data leakage).
- Extracted numeric `day` from `dteday` and applied One-Hot Encoding to `season` and `weathersit`.

## 4. Exploratory Data Analysis (EDA)
- **Hour (`hr`):** Primary driver; working days peak during 8 AM and 5–6 PM rush hours, while weekends peak between 12 PM and 4 PM.
- **Weather & Temperature:** Higher temperatures (`temp`/`atemp`) increase demand, while high humidity (`hum`) and rain/snow (`weathersit` 3 & 4) significantly reduce rentals.

## 5. Model Selection & Evaluation
- **Algorithm:** Linear Regression (`scikit-learn`), trained on an 80/20 train-test split (`random_state=42`).
- **Evaluation:** Evaluated using R² Score, Mean Absolute Error (MAE), and Root Mean Squared Error (RMSE) on unseen test data.

## 6. How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
