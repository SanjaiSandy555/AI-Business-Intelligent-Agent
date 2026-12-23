
import os
import uuid
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from functools import wraps

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session,
    send_file
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from werkzeug.utils import secure_filename

from database.db import get_db_connection
from modules.forecasting import run_forecasting

from config import (
    BASE_DIR,
    UPLOAD_FOLDER,
    MAX_CONTENT_LENGTH,
    SECRET_KEY,
    REQUIRED_COLUMNS,
    NUMERIC_COLUMNS
)


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

app = Flask(__name__)

app.secret_key = SECRET_KEY

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ==========================================
# LOGIN PROTECTION
# ==========================================

def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if "user_id" not in session:

            flash("Please login to access this page.", "warning")

            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return wrapper
# ==========================================
# DATASET HELPER FUNCTIONS
# ==========================================

def get_dataset():

    filename = session.get("dataset_file")

    if not filename:
        return None

    path = os.path.join(UPLOAD_FOLDER, filename)

    if not os.path.isfile(path):
        return None

    try:
        return pd.read_csv(path)
    except Exception:
        return None


def get_kpis(df):

    if df is None or df.empty:
        return {}

    sales = pd.to_numeric(df["Sales"], errors="coerce")
    profit = pd.to_numeric(df["Profit"], errors="coerce")
    quantity = pd.to_numeric(df["Quantity"], errors="coerce")

    total_sales = sales.sum()
    total_profit = profit.sum()
    total_quantity = quantity.sum()

    return {
        "total_sales": round(float(total_sales), 2),
        "total_profit": round(float(total_profit), 2),
        "total_orders": int(df["Order_ID"].nunique()),
        "total_products": int(df["Product_ID"].nunique()),
        "total_quantity": int(total_quantity),
        "profit_margin": round(
            float(total_profit / total_sales * 100), 2
        ) if total_sales != 0 else 0,
        "average_order_value": round(
            float(total_sales / df["Order_ID"].nunique()), 2
        ) if df["Order_ID"].nunique() else 0
    }


def validate_csv(path):

    try:
        df = pd.read_csv(path, encoding="utf-8-sig")

    except UnicodeDecodeError:
        try:
            df = pd.read_csv(path, encoding="latin1")
        except Exception:
            return None, ["Unable to decode CSV file."]

    except Exception as e:
        return None, [f"CSV reading error: {str(e)}"]

    errors = []

    if df.empty:
        return None, ["The uploaded CSV has no records."]

    if list(df.columns) != REQUIRED_COLUMNS:
        return None, [
            "Column names or column order do not match the required template."
        ]

    if df.isnull().any().any():
        errors.append("Missing values were detected. Clean the data before analysis.")

    for column in NUMERIC_COLUMNS:

        values = pd.to_numeric(df[column], errors="coerce")

        if values.isnull().any():
            errors.append(
                f"{column} contains invalid numerical values."
            )

    dates = pd.to_datetime(df["Order_Date"], errors="coerce")

    if dates.isnull().any():
        errors.append("Order_Date contains invalid dates.")

    if df.duplicated().any():
        errors.append("Duplicate complete records were detected.")

    if df["Order_ID"].astype(str).str.strip().eq("").any():
        errors.append("Order_ID contains empty values.")

    if df["Product_ID"].astype(str).str.strip().eq("").any():
        errors.append("Product_ID contains empty values.")

    if not errors:

        df["Order_Date"] = dates

        for column in NUMERIC_COLUMNS:
            df[column] = pd.to_numeric(df[column])

        if (df["Quantity"] <= 0).any():
            errors.append("Quantity must be greater than zero.")

        if (df["Unit_Price"] < 0).any():
            errors.append("Unit_Price cannot be negative.")

        if (df["Sales"] < 0).any():
            errors.append("Sales cannot be negative.")

        if (df["Discount"] < 0).any():
            errors.append("Discount cannot be negative.")

    return df, errors


def require_dataset():

    df = get_dataset()

    if df is None:
        flash("Please upload a valid sales dataset first.", "warning")
        return None

    return df


# ==========================================
# HOME / DASHBOARD
# ==========================================

@app.route("/dashboard")
@login_required
def dashboard():

    df = get_dataset()

    kpis = get_kpis(df) if df is not None else {}

    return render_template(
        "dashboard.html",
        kpis=kpis,
        dataset_loaded=df is not None
    )

# ==========================================
# CSV TEMPLATE DOWNLOAD
# ==========================================

@app.route("/download-template")
def download_template():

    data = {column: [] for column in REQUIRED_COLUMNS}

    df = pd.DataFrame(data)

    path = os.path.join(
        UPLOAD_FOLDER,
        "sales_template.csv"
    )

    df.to_csv(path, index=False)

    return send_file(
        path,
        as_attachment=True,
        download_name="sales_template.csv"
    )


# ==========================================
# UPLOAD PAGE
# ==========================================

@app.route("/upload", methods=["GET", "POST"])
def upload():

    if request.method == "POST":

        file = request.files.get("file")

        if file is None or file.filename == "":
            flash("Please select a CSV file.", "danger")
            return redirect(url_for("upload"))

        if not file.filename.lower().endswith(".csv"):
            flash("Only CSV files are accepted.", "danger")
            return redirect(url_for("upload"))

        safe_name = secure_filename(file.filename)

        if not safe_name:
            flash("Invalid filename.", "danger")
            return redirect(url_for("upload"))

        unique_name = f"{uuid.uuid4().hex}_{safe_name}"

        path = os.path.join(
            UPLOAD_FOLDER,
            unique_name
        )

        file.save(path)

        df, errors = validate_csv(path)

        if errors:

            os.remove(path)

            for error in errors:
                flash(error, "danger")

            return redirect(url_for("upload"))

        # Remove the previous uploaded dataset
        old_file = session.get("dataset_file")

        if old_file:

            old_path = os.path.join(UPLOAD_FOLDER, old_file)

            if os.path.isfile(old_path):
                os.remove(old_path)

        session["dataset_file"] = unique_name
        session["dataset_name"] = safe_name

        flash("Dataset uploaded and validated successfully!", "success")

        return redirect(url_for("dashboard"))

    return render_template(
        "upload.html",
        required_columns=REQUIRED_COLUMNS
    )


# ==========================================
# DATA EXPLORER
# ==========================================

@app.route("/data-explorer")
def data_explorer():

    df = require_dataset()

    if df is None:
        return redirect(url_for("upload"))

    preview = df.head(100).to_dict(orient="records")

    return render_template(
        "data_explorer.html",
        columns=df.columns.tolist(),
        records=preview,
        total_rows=len(df)
    )


# ==========================================
# ANALYTICS
# ==========================================

@app.route("/analytics")
def analytics():

    df = require_dataset()

    if df is None:
        return redirect(url_for("upload"))

    kpis = get_kpis(df)

    data = df.copy()

    data["Order_Date"] = pd.to_datetime(data["Order_Date"])

    monthly = (
        data.groupby(data["Order_Date"].dt.to_period("M"))["Sales"]
        .sum()
        .reset_index()
    )

    monthly["Month"] = monthly["Order_Date"].astype(str)

    monthly_chart = px.line(
        monthly,
        x="Month",
        y="Sales",
        markers=True,
        title="Monthly Sales Trend"
    )

    monthly_chart.update_layout(
        template="plotly_white",
        xaxis_title="Month",
        yaxis_title="Sales"
    )

    monthly_chart_html = monthly_chart.to_html(
        full_html=False,
        include_plotlyjs="cdn"
    )

    products = (
        data.groupby("Product_Name")["Sales"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    product_chart = px.bar(
        products,
        x="Product_Name",
        y="Sales",
        title="Top 10 Products by Sales"
    )

    product_chart.update_layout(template="plotly_white")

    product_chart_html = product_chart.to_html(
        full_html=False,
        include_plotlyjs=False
    )

    return render_template(
        "analytics.html",
        kpis=kpis,
        monthly_chart=monthly_chart_html,
        product_chart=product_chart_html
    )


# ==========================================
# FORECASTING
# ==========================================


@app.route("/forecasting", methods=["GET", "POST"])
def forecasting():

    df = get_dataset()

    result = None
    error = None
    chart_html = None

    if df is None:
        error = "Please upload a dataset first."

    elif request.method == "POST":

        target = request.form.get("target", "Sales")
        horizon = int(request.form.get("horizon", 3))

        try:
            result = run_forecasting(
                df,
                target,
                horizon
            )

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=result["monthly_series"].index,
                y=result["monthly_series"].values,
                mode="lines+markers",
                name="Historical Data"
            ))

            fig.add_trace(go.Scatter(
                x=result["forecast"]["Date"],
                y=result["forecast"]["Forecast"],
                mode="lines+markers",
                name="Future Forecast",
                line=dict(dash="dash")
            ))

            fig.update_layout(
                title=target + " Forecast",
                xaxis_title="Month",
                yaxis_title=target,
                template="plotly_white",
                height=450
            )

            chart_html = fig.to_html(
                full_html=False,
                include_plotlyjs="cdn"
            )

        except Exception as e:
            error = str(e)

    return render_template(
        "forecasting.html",
        result=result,
        error=error,
        chart_html=chart_html
    )

# ==========================================
# ANOMALY DETECTION
# ==========================================

@app.route("/anomalies")
def anomalies():

    df = require_dataset()

    if df is None:
        return redirect(url_for("upload"))

    return render_template(
        "anomalies.html",
        total_records=len(df)
    )


# ==========================================
# AI ASSISTANT
# ==========================================

@app.route("/ai-assistant", methods=["GET", "POST"])
def ai_assistant():

    df = require_dataset()

    if df is None:
        return redirect(url_for("upload"))

    answer = None
    question = ""

    if request.method == "POST":

        question = request.form.get("question", "").strip()

        if not question:
            answer = "Please enter a business question."

        else:

            q = question.lower()

            kpis = get_kpis(df)

            if "profit" in q and ("highest" in q or "top" in q):

                result = (
                    df.groupby("Product_Name")["Profit"]
                    .sum()
                    .sort_values(ascending=False)
                    .head(5)
                )

                answer = "Top profitable products:\n" + result.to_string()

            elif "sales" in q and ("highest" in q or "top" in q):

                result = (
                    df.groupby("Product_Name")["Sales"]
                    .sum()
                    .sort_values(ascending=False)
                    .head(5)
                )

                answer = "Top selling products:\n" + result.to_string()

            elif "total sales" in q:

                answer = f"Total sales are {kpis['total_sales']:,.2f}."

            elif "total profit" in q:

                answer = f"Total profit is {kpis['total_profit']:,.2f}."

            elif "orders" in q:

                answer = f"Total unique orders: {kpis['total_orders']}."

            else:

                answer = (
                    "I can currently answer questions about total sales, "
                    "total profit, orders, and top products. "
                    "Natural-language LLM integration will be added in a later phase."
                )

    return render_template(
        "ai_assistant.html",
        answer=answer,
        question=question
    )


# ==========================================
# RECOMMENDATIONS
# ==========================================

@app.route("/recommendations")
def recommendations():

    df = require_dataset()

    if df is None:
        return redirect(url_for("upload"))

    kpis = get_kpis(df)

    products = (
        df.groupby("Product_Name")
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum")
        )
        .sort_values("Profit", ascending=False)
    )

    recommendations_list = []

    if not products.empty:

        best_product = products.index[0]

        recommendations_list.append(
            f"{best_product} is your highest-profit product in this dataset. "
            "Consider reviewing its availability and sales strategy."
        )

    if kpis["profit_margin"] < 10:

        recommendations_list.append(
            "Your overall profit margin is below 10%. "
            "Review product costs and discount levels."
        )

    if kpis["profit_margin"] >= 10:

        recommendations_list.append(
            "Your overall profit margin is at least 10%. "
            "Monitor whether this performance is consistent across products."
        )

    return render_template(
        "recommendations.html",
        kpis=kpis,
        recommendations=recommendations_list
    )


# ==========================================
# REPORTS
# ==========================================

@app.route("/reports")
def reports():

    df = require_dataset()

    if df is None:
        return redirect(url_for("upload"))

    kpis = get_kpis(df)

    return render_template(
        "reports.html",
        kpis=kpis,
        total_records=len(df)
    )


@app.route("/download-report")
def download_report():

    df = require_dataset()

    if df is None:
        return redirect(url_for("upload"))

    kpis = get_kpis(df)

    report = pd.DataFrame(
        [
            {"Metric": key, "Value": value}
            for key, value in kpis.items()
        ]
    )

    path = os.path.join(
        UPLOAD_FOLDER,
        "business_summary.csv"
    )

    report.to_csv(path, index=False)

    return send_file(
        path,
        as_attachment=True,
        download_name="business_summary.csv"
    )


# ==========================================
# ERROR HANDLING
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    flash("Maximum upload size is 10 MB.", "danger")

    return redirect(url_for("upload"))


@app.route("/")
def index():

    if "user_id" in session:
        return redirect(url_for("dashboard"))

    return render_template("index.html")


@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        full_name = request.form.get("full_name", "").strip()

        email = request.form.get("email", "").strip().lower()

        password = request.form.get("password", "")

        confirm_password = request.form.get("confirm_password", "")

        if not full_name or not email or not password:

            flash("Please fill in all required fields.", "danger")

            return redirect(url_for("register"))

        if password != confirm_password:

            flash("Passwords do not match.", "danger")

            return redirect(url_for("register"))

        if len(password) < 8:

            flash("Password must contain at least 8 characters.", "danger")

            return redirect(url_for("register"))

        hashed_password = generate_password_hash(password)

        connection = None
        cursor = None

        try:

            connection = get_db_connection()

            cursor = connection.cursor()

            query = """
                INSERT INTO users (full_name, email, password)
                VALUES (%s, %s, %s)
            """

            cursor.execute(
                query,
                (full_name, email, hashed_password)
            )

            connection.commit()

            flash("Registration successful! Please login.", "success")

            return redirect(url_for("login"))

        except Exception as e:

            if connection and connection.is_connected():
                connection.rollback()

            if "1062" in str(e):
                flash("This email is already registered.", "warning")
            else:
                flash("Registration failed. Please check your database connection.", "danger")

        finally:

            if cursor:
                cursor.close()

            if connection and connection.is_connected():
                connection.close()

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():

    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()

        password = request.form.get("password", "")

        connection = None
        cursor = None

        try:

            connection = get_db_connection()

            cursor = connection.cursor(dictionary=True)

            query = """
                SELECT id, full_name, email, password, role
                FROM users
                WHERE email = %s
            """

            cursor.execute(query, (email,))

            user = cursor.fetchone()

            if user and check_password_hash(user["password"], password):

                session.clear()

                session["user_id"] = user["id"]

                session["user_name"] = user["full_name"]

                session["user_role"] = user["role"]

                flash("Welcome back!", "success")

                return redirect(url_for("dashboard"))

            flash("Invalid email or password.", "danger")

        except Exception:

            flash("Unable to connect to the database.", "danger")

        finally:

            if cursor:
                cursor.close()

            if connection and connection.is_connected():
                connection.close()

    return render_template("login.html")

@app.route("/logout")
def logout():

    session.clear()

    flash("You have been logged out.", "info")

    return redirect(url_for("index"))
# ==========================================
# APPLICATION START
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
