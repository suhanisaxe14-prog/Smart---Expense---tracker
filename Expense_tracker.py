# ...existing code...
from dataclasses import dataclass, asdict
import csv
import os
import calendar
import datetime
import argparse
import sys
import hashlib
from typing import List, Dict, Optional
from sklearn.linear_model import LinearRegression
import pandas as pd
import numpy as np


DEFAULT_CSV = "expenses.csv"
USERS_CSV = "users.csv"
DEFAULT_CATEGORIES = ["🍔 Food", "🏠 Home", "💼 Work", "🎉 Fun", "✨ Misc"]


@dataclass
class Expense:
    name: str
    amount: float
    category: str
    date: datetime.date
    username: str


def get_categories() -> List[str]:
    return DEFAULT_CATEGORIES.copy()

# --USER AUTHENTICATION LOGIC--

def hash_password(password: str) -> str:
    """Hashes a password using SHA-256."""
    return hashlib.sha256(password.encode()).hexdigest()

def load_users() -> Dict[str, str]:
    """Loads users from the CSV file into a dictionary {username: password_hash}."""
    if not os.path.exists(USERS_CSV):
        return {}
    users = {}
    with open(USERS_CSV, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2:
                users[row[0]] = row[1]
    return users


def save_user(username, password_hash):
    """Appends a new user to the CSV file."""
    with open(USERS_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([username, password_hash])

def authenticate_user(username, password) -> bool:
    """Returns True if username exists and password matches."""
    users = load_users()
    if username in users:
        return users[username] == hash_password(password)
    return False

def register_user(username, password) -> bool:
    """Registers a new user. Returns True if successful, False if username exists."""
    users = load_users()
    if username in users:
        return False
    save_user(username, hash_password(password))
    return True


# --- EXPENSE LOGIC ---

def save_expense(expense: Expense, path: str = DEFAULT_CSV) -> None:
    file_exists = os.path.exists(path)
    if not hasattr(expense, 'date') or expense.date is None:
        expense.date = datetime.date.today()

    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["name", "amount", "category", "date", "username"])
        writer.writerow([expense.name, f"{expense.amount:.2f}", expense.category, expense.date.isoformat(), expense.username])


def load_expenses(username: str, path: str = DEFAULT_CSV) -> List[Expense]:
    if not os.path.exists(path):
        return []
    rows: List[Expense] = []

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            if row[0].strip().lower() == "name":
                continue

            try:
              
              if len(row) < 4:
                continue
            
              name = row[0].strip()
              amount = float(row[1])
              category = row[2].strip()
              date_str = row[3].strip()
              date = datetime.date.fromisoformat(date_str)

              row_user = row[4].strip() if len(row) > 4 else "default"
                
                # Only return expenses belonging to this user
              if row_user == username:
                    rows.append(Expense(name=name, amount=amount, category=category, date=date, username=row_user))
            except ValueError:
                continue
    return rows


def summarize_expenses(expenses: List[Expense], budget: float,
                       now: Optional[datetime.datetime] = None) -> Dict:
    now = now or datetime.datetime.now()
    total = sum(e.amount for e in expenses)
    by_cat: Dict[str, float] = {}
    for e in expenses:
        if e.date.year == now.year and e.date.month == now.month:
           by_cat[e.category] = by_cat.get(e.category, 0.0) + e.amount

    days_in_month = calendar.monthrange(now.year, now.month)[1]
    remaining_days = max(1, days_in_month - now.day + 1)
    remaining_budget = budget - total
    daily_budget = remaining_budget / remaining_days

    return {
        "total": total,
        "by_category": by_cat,
        "remaining_budget": remaining_budget,
        "daily_budget": daily_budget,
        "remaining_days": remaining_days,
    }


def print_summary(summary: Dict) -> None:
    print("Summary")
    print("-------")
    print(f"Total spent: Rs{summary['total']:.2f}")
    print(f"Remaining budget: Rs{summary['remaining_budget']:.2f}")
    print(f"Remaining days (incl today): {summary['remaining_days']}")
    print(f"Daily budget: Rs{summary['daily_budget']:.2f}")
    if summary["by_category"]:
        print("\nBy category:")
        for cat, amt in summary["by_category"].items():
            print(f"  {cat}: Rs{amt:.2f}")


def prompt_add_expense(username: str = "default", path: str = DEFAULT_CSV) -> Expense:
    # name
    while True:
        name = input("Expense name: ").strip()
        if name:
            break
        print("Name required.")

    # amount
    while True:
        s = input("Amount: ").strip()
        try:
            amount = float(s)
            if amount < 0:
                print("Amount must be non-negative.")
                continue
            break
        except ValueError:
            print("Enter a valid number (e.g. 12.50).")

    # category
    cats = get_categories()
    while True:
        print("Select category:")
        for i, c in enumerate(cats, 1):
            print(f"  {i}. {c}")
        sel = input(f"Enter number [1-{len(cats)}] (or press enter to use '{cats[0]}'): ").strip()
        if sel == "":
            category = cats[0]
            break
        try:
            idx = int(sel) - 1
            if 0 <= idx < len(cats):
                category = cats[idx]
                break
        except ValueError:
            pass
        print("Invalid selection.")

    exp_date = datetime.date.today()

    exp = Expense(name=name, amount=amount, category=category, date=exp_date, username=username)
    save_expense(exp, path=path)
    print(f"Saved: {exp.name} — Rs{exp.amount:.2f} — {exp.category} on {exp_date}")
    return exp


def train_linear_regression_forecaster(expenses: List[Expense], now:Optional[datetime.datetime]=None):
    now = now or datetime.datetime.now()

    #Filter expenses for the current month
    current_month_expenses = [e for e in expenses if e.date.year == now.year and e.date.month == now.month]

    if not current_month_expenses:
        return None, 0.0
    
    # Prepare date for Linear Regression
    df = pd.DataFrame([asdict(e) for e in current_month_expenses])
    if df.empty:
        return None, 0.0
    
    df['day_of_month'] = df['date'].apply(lambda x: x.day)

 # Calculate cumulative spending for each day
    daily_spend = df.groupby('day_of_month')['amount'].sum().reset_index()
    daily_spend['cumulative_spent'] = daily_spend['amount'].cumsum()


    # We need at least 2 data points (days) to fit a line
    if len(daily_spend) < 2:
        return None, daily_spend['cumulative_spent'].iloc[-1] if not daily_spend.empty else 0.0
    
    X = daily_spend[['day_of_month']]
    Y = daily_spend['cumulative_spent']


# Train Linear Regression model
    model = LinearRegression()
    model.fit(X,Y)

    current_spent = daily_spend['cumulative_spent'].iloc[-1]

    return model, current_spent

def predict_monthly_total(model: LinearRegression, current_spent: float, now:Optional[datetime.datetime] = None) -> Optional[float]:
    if model is None:
        return None
    
    now = now or datetime.datetime.now()
    days_in_month = calendar.monthrange(now.year, now.month)[1]

    # Predict the spending on the last day of the month
    X_pred = np.array([[days_in_month]])

    predicted_total = model.predict(X_pred)[0]

    #Prediction should not be less than current spending if data is trending linearly
    #We use max(current_spent, predicted_total) to avoid reporting a forecasting lower than what,s already spent.
    return max(current_spent, predicted_total)



def cli(argv: Optional[List[str]] = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(prog="expense_tracker", description="Simple expense tracker backend")
    sub = parser.add_subparsers(dest="cmd")

    p_add = sub.add_parser("add", help="Add an expense (interactive)")
    p_add.add_argument("--path", default=DEFAULT_CSV, help="CSV file path")

    p_summary = sub.add_parser("summary", help="Show summary")
    p_summary.add_argument("--path", default=DEFAULT_CSV, help="CSV file path")
    p_summary.add_argument("--budget", type=float, default=20000.0, help="Monthly budget")


    cli_user = "default_cli_user"

    if not argv:
        # default: run interactive add then show summary
        try:
            prompt_add_expense(username=cli_user, path=DEFAULT_CSV)
        except (KeyboardInterrupt, EOFError):
            print()
            return 0
        rows = load_expenses(path=DEFAULT_CSV)
        s = summarize_expenses(rows, budget=20000.0)
        print_summary(s)
        return 0

    args = parser.parse_args(argv)
    if args.cmd == "add":
        try:
            prompt_add_expense(username=cli_user, path=args.path)
        except (KeyboardInterrupt, EOFError):
            print()
            return 0
        return 0
    if args.cmd == "summary":
        rows = load_expenses(username=cli_user, path=args.path)
        s = summarize_expenses(rows, budget=args.budget)
        print_summary(s)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(cli())
# ...existing code... 