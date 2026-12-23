
import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

MAX_CONTENT_LENGTH = 10 * 1024 * 1024

SECRET_KEY = os.getenv(
    "SECRET_KEY",
    "change-this-secret-before-deployment"
)

REQUIRED_COLUMNS = [
    "Order_ID",
    "Order_Date",
    "Product_ID",
    "Product_Name",
    "Category",
    "Quantity",
    "Unit_Price",
    "Sales",
    "Discount",
    "Profit",
    "Region"
]

NUMERIC_COLUMNS = [
    "Quantity",
    "Unit_Price",
    "Sales",
    "Discount",
    "Profit"
]
