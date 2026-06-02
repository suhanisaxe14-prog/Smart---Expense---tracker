##  How the Smart Forecasting Engine Works

This application utilizes Machine Learning to help users anticipate month-end budget overruns before they happen. 

1. **Data Aggregation:** The app reads the user's specific expense rows from `expenses.csv` and filters for the current active month.
2. **Feature Engineering:** It groups expenses by the `day_of_month` and calculates the **cumulative spending** up to that day.
3. **Model Training:** A `scikit-learn` `LinearRegression` model is trained dynamically in the background:
   * **X (Feature):** Day of the month (1 to 31)
   * **Y (Target):** Cumulative amount spent in Rupees (₹)
4. **Prediction:** The trained model projects a linear trendline out to the final day of the month (`calendar.monthrange`) to estimate the total projected expenditure.
5. **Smart Logic Guardrails:** The system applies a `max(current_spent, predicted_total)` filter to guarantee the forecast never unrealistically dips below what has already been spent if spending slows down near the end of the month.
