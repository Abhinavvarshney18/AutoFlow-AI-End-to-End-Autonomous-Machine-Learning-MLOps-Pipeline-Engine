import csv
import io
import math

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

from app.features import column_kinds


MAX_UPLOAD = 15 * 1024 * 1024
MAX_ROWS = 50_000
MAX_COLUMNS = 81


def read_csv(source):
    return pd.read_csv(source, encoding="utf-8-sig", low_memory=False).replace(
        [np.inf, -np.inf], np.nan
    )


def validate_csv(raw):
    if not raw or len(raw) > MAX_UPLOAD:
        raise ValueError("Upload a UTF-8 CSV file up to 15 MB.")
    try:
        decoded = raw.decode("utf-8-sig")
        reader = csv.reader(io.StringIO(decoded, newline=""), strict=True)
        columns = next(reader, [])
        if not 2 <= len(columns) <= MAX_COLUMNS:
            raise ValueError("The CSV needs 2–81 columns, including the target.")
        if any(not name.strip() or len(name) > 120 or not name.isprintable() for name in columns):
            raise ValueError("Every CSV column needs a printable name of up to 120 characters.")
        if len(set(columns)) != len(columns):
            raise ValueError("CSV column names must be unique.")
        count = 0
        for number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(columns):
                raise ValueError(f"CSV record {number} has {len(row)} fields. Expected {len(columns)}.")
            count += 1
            if count > MAX_ROWS:
                raise ValueError("The CSV may contain up to 50,000 rows.")
        frame = read_csv(io.StringIO(decoded))
    except (UnicodeError, csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError("The file could not be read as a UTF-8, comma-separated CSV.") from exc
    if len(frame) < 20:
        raise ValueError("Upload a dataset with at least 20 rows.")
    return frame


def infer_task(series):
    values = series.dropna()
    if not pd.api.types.is_numeric_dtype(values):
        return "classification"
    distinct = values.nunique()
    is_integer = len(values) > 0 and np.equal(np.mod(values, 1), 0).all()
    if is_integer and distinct <= min(20, max(2, int(math.sqrt(len(values))))):
        return "classification"
    return "regression"


def describe(frame):
    kinds = column_kinds(frame)
    preview = frame.head(8).to_json(orient="records", date_format="iso")
    return {
        "rows": len(frame),
        "columns": [
            {"name": name, "kind": kind, "missing": int(frame[name].isna().sum()),
             "suggested_task": infer_task(frame[name])}
            for name, kind in kinds.items()
        ],
        "missing": int(frame.isna().sum().sum()),
        "duplicates": int(frame.duplicated().sum()),
        "preview": preview,
    }


def examples():
    rng = np.random.default_rng(24)
    n = 650
    tenure = rng.integers(1, 73, n)
    charges = rng.uniform(24, 126, n).round(2)
    contract = rng.choice(["Monthly", "Annual", "Two years"], n, p=[.56, .29, .15])
    tickets = rng.poisson(1.4, n)
    logit = -2.0 + 1.5 * (contract == "Monthly") - .056 * (tenure - 30) + .32 * tickets
    logit += .018 * (charges - 60) + rng.normal(0, .55, n)
    churn = pd.DataFrame({
        "tenure_months": tenure, "monthly_charge": charges, "contract_type": contract,
        "support_tickets": tickets, "auto_pay": rng.choice(["Yes", "No"], n),
        "internet_service": rng.choice(["Fiber", "DSL", "None"], n, p=[.55, .32, .13]),
        "churned": np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No"),
    })
    churn.loc[rng.choice(n, 15, replace=False), "monthly_charge"] = np.nan
    size = rng.integers(600, 3500, 500)
    age = rng.integers(0, 105, 500)
    district = rng.choice(["Central", "North", "West"], 500)
    bedrooms = np.clip((size / 650 + rng.normal(0, .8, 500)).round(), 1, 6).astype(int)
    price = 52_000 + size * 139 - age * 590 + (district == "Central") * 83_000
    price = (price + rng.normal(0, 33_000, 500)).round(2)
    homes = pd.DataFrame({"area_sqft": size, "bedrooms": bedrooms, "age_years": age,
                          "district": district, "sale_price": price})
    iris = load_iris(as_frame=True)
    flowers = iris.data.copy()
    flowers["species"] = [iris.target_names[index] for index in iris.target]
    return [
        ("demo-churn", "Customer Churn", "churned", "classification", churn),
        ("demo-homes", "House Prices", "sale_price", "regression", homes),
        ("demo-iris", "Iris Species", "species", "classification", flowers),
    ]
