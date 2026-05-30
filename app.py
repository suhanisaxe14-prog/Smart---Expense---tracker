import datetime
import streamlit as st
import pandas as pd
import os
from dataclasses import asdict
import csv
import time
# registration


st.set_page_config(page_title="Expense Tracker", layout="centered")

if "ml_forecaster" not in st.session_state:st.session_state["ml_forecaster"] = None

from Expense_tracker import (
    Expense,
    get_categories,
    save_expense,
    load_expenses,
    summarize_expenses,
    train_linear_regression_forecaster,
    predict_monthly_total,
    DEFAULT_CSV,
    authenticate_user,
    register_user,
)

# --- AUTHENTICATION STATE MANAGEMENT ---
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False
if "username" not in st.session_state:
    st.session_state["username"] = None
if "ml_forecaster" not in st.session_state:
    st.session_state["ml_forecaster"] = None

# --- AUTHENTICATION UI ---

def login_page():
    st.title("🔐 Login")
    
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submit = st.form_submit_button("Login")
        
        if submit:
            if authenticate_user(username, password):
                st.session_state["logged_in"] = True
                st.session_state["username"] = username
                st.success(f"Welcome back, {username}!")
                time.sleep(1) # Brief pause to show success message
                st.rerun()
            else:
                st.error("Invalid username or password")

def register_page():
    st.title("📝 Register")
    
    with st.form("register_form"):
        username = st.text_input("Choose Username")
        password = st.text_input("Choose Password", type="password")
        confirm_password = st.text_input("Confirm Password", type="password")
        submit = st.form_submit_button("Register")
        
        if submit:
            if password != confirm_password:
                st.error("Passwords do not match!")
            elif len(password) < 4:
                st.error("Password must be at least 4 characters long.")
            elif not username:
                st.error("Username is required.")
            else:
                success = register_user(username, password)
                if success:
                    st.success("Account created successfully! Please login.")
                else:
                    st.error("Username already exists. Please choose another.")

def logout():
    st.session_state["logged_in"] = False
    st.session_state["username"] = None
    st.session_state["ml_forecaster"] = None
    st.rerun()

# --- MAIN APP LOGIC ---

if not st.session_state["logged_in"]:
    # Show Login/Register tabs
    tab1, tab2 = st.tabs(["Login", "Register"])
    with tab1:
        login_page()
    with tab2:
        register_page()

else:
    # User is logged in, show the main app
    current_user = st.session_state["username"]
    
    # Sidebar logout button
    st.sidebar.write(f"Logged in as: **{current_user}**")
    if st.sidebar.button("Logout"):
        logout()
    
    st.title(f"Expense Tracker")


rows = load_expenses(username=current_user, path=DEFAULT_CSV)

# Train ML model once and get current spent
# Model is stored in session_state to avoid retraining on every interaction
if st.session_state["ml_forecaster"] is None:
    st.session_state["ml_forecaster"], st.session_state["current_spent"] = train_linear_regression_forecaster(rows)

# BUDGET INPUT
sidebar_budget = st.sidebar.number_input("Monthly budget (in Rs)", min_value=0.0, step=50.0, format="%.2f")

if sidebar_budget <= 0:
    st.info("Please set your monthly budget in the sidebar to begin.")
    st.stop()

# ML WARNING SECTION (LINEAR REGRESSSION FORECASTING)
st.subheader(" ⚠️ Smart Spending Forecasting")
s = summarize_expenses(rows, float(sidebar_budget))    

# 2. Linear Regression Forecasting Warning
# 2. Linear Regression Forecasting Warning
if "ml_forecaster" in st.session_state:
    # FIXED SPELLING HERE: "predicted" instead of "predected"
    predicted_total = predict_monthly_total(st.session_state["ml_forecaster"], st.session_state.get("current_spent", 0))
else:
    predicted_total = None

# Only show the forecast if we actually have a number!
if predicted_total is not None and predict_monthly_total > 0:
    # Display forecast metric
    st.metric("Predicted Total Monthly Spend", f"₹{predicted_total:.2f}")

    # Display warning based on forecast
    if predicted_total > sidebar_budget:
        over_budget = predicted_total - sidebar_budget
        st.error(f"🚨 **FORECAST WARNING!** Based on current trend, you will overspend by ₹{over_budget:.2f}")
    elif predicted_total > sidebar_budget * 0.9:
        st.warning(f"⚠️ **FORECAST CAUTION!** You are projected to use over 90% of your budget.")
    else:
        st.success(f"✅ **STATUS:** You are projected to stay within budget.")
else:
    st.info("Gathering more data to generate predictions...")
st.markdown("---")


with st.form("add_expense", clear_on_submit=True):
    st.subheader("Add Expense")
    name = st.text_input("Name")
    amount = st.number_input("Amount", min_value=0.0, format="%.2f")
    category = st.selectbox("Category", get_categories())
    submitted = st.form_submit_button("Save Expense")

    if submitted:
        if not name:
            st.error("Name is required.")
        else:
            exp = Expense(name=name.strip(), amount=float(amount), category=category, date=datetime.date.today(), username=current_user)
            save_expense(exp, path=DEFAULT_CSV)
            st.success(f"Saved: {exp.name} — ₹{exp.amount:.2f} — {exp.category}")
            st.session_state["ml_forecaster"] = None
            st.rerun()

# Load and display recorded expenses
# Load and display recorded expenses
rows = load_expenses(username=current_user, path=DEFAULT_CSV)

st.subheader("Recorded Expenses")
if rows:
    import pandas as pd
    df = pd.DataFrame([asdict(r) for r in rows])
    display_df = df.drop(columns=['username'])
    st.dataframe(display_df, use_container_width=True)

    # Add: Select and remove an expense by index
    index_to_delete = st.number_input(
        "Enter the index number to delete (see table above)", 
        min_value=0, 
        max_value=len(df)-1 if len(df) > 0 else 0,
        step=1
    )
    if st.button("Delete selected expense"):
            # Strategy: Load ALL expenses, remove the specific one belonging to this user, save ALL back.
            
            if not os.path.exists(DEFAULT_CSV):
                st.error("Database file not found.")
            else:
                all_rows = []
                with open(DEFAULT_CSV, "r", encoding="utf-8") as f:
                    reader = csv.reader(f)
                    all_rows = list(reader)
                

                    target_expense = rows[index_to_delete]
                    
                    header = all_rows[0]
            data_rows = all_rows[1:]
            
            new_data_rows = []
            deleted = False
            
            for row in data_rows:
                # row structure: name, amount, category, date, username
                if len(row) >= 5 and not deleted:
                    r_name = row[0]
                    r_amt = float(row[1])
                    r_cat = row[2]
                    r_date = row[3]
                    r_user = row[4]
                   
                    if (r_user == current_user and 
                            r_name == target_expense.name and 
                            abs(r_amt - target_expense.amount) < 0.001 and 
                            r_date == target_expense.date.isoformat()):
                            deleted = True
                            continue # This is the deletion
                        
                new_data_rows.append(row)

            with open(DEFAULT_CSV, "w", encoding="utf-8", newline="") as f:
                 writer = csv.writer(f)
                 writer.writerow(header)
                 writer.writerows(new_data_rows)
                        
            st.success("Expense deleted.")
            st.session_state["ml_forecaster"] = None
            time.sleep(1)
            st.rerun()

else:
    st.info("No expenses recorded yet.")

# Summary
st.subheader("Summary")
s = summarize_expenses(rows, float(sidebar_budget))
if not rows or s["total"] == 0:
    daily_budget_value = 0
else:
    daily_budget_value = s["daily_budget"]

col1, col2, col3 = st.columns(3)
col1.metric("Total Spent", f"₹{s['total']:.2f}")
col2.metric("Budget Remaining", f"₹{s['remaining_budget']:.2f}")
col3.metric("Daily Budget", f"₹{s['daily_budget']:.2f}")


# 1. Budget Overrun Warning (Immediate)
if s['remaining_budget'] < 0:
    st.error(f" 🚨**BUDGET ALERT!** You are Over budget by ₹{abs(s['remaining_budget']):.2f}!")


if s["by_category"]:
    try:
        import pandas as pd
        import altair as alt
        cat_df = pd.DataFrame({
            "Category": list(s["by_category"].keys()),
            "Amount": list(s["by_category"].values())
        })

        category_colors = {
            "🍔 Food": "#EFA63F",   # orange
            "🏠 Home": "#6FCAD6",   # light blue
            "💼 Work": "#AE8FE7",   # purple
            "🎉 Fun": "#51E251",    # green
            "✨ Misc": "#FF6961"    # red
        }

        domain = list(category_colors.keys())
        range_ = list(category_colors.values())

        chart = alt.Chart(cat_df).mark_bar().encode(
            x="Category",
            y="Amount",
            color=alt.Color("Category", scale=alt.Scale(domain=domain, range=range_)), # Color encoding added
            tooltip=["Category", "Amount"] # Add tooltip for interactivity
        ).properties(
            width=350,  # Adjusted width for better view
            height=400
        )
        
        st.altair_chart(chart, use_container_width=True)
    except Exception as e:
        st.write(f"Could not generate chart: {e}")
        st.write(s["by_category"])
         

# Run with: in terminal -> streamlit run streamlit_ui.py
# ...existing code...