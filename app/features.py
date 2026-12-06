"""Pickle-safe preprocessing shared by training and standalone serving."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def column_kinds(frame):
    kinds = {}
    for key, column in frame.items():
        if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
            kinds[key] = "number"
            continue
        values = column.dropna().astype(str).head(200)
        looks_like_date = values.str.match(r"^\d{4}-\d{2}-\d{2}(?:[T ].*)?$").mean()
        kinds[key] = "category"
        if looks_like_date >= .9:
            parsed = pd.to_datetime(values, errors="coerce", format="mixed", utc=True)
            if parsed.notna().mean() >= .9:
                kinds[key] = "date"
    return kinds


class FeatureBuilder(TransformerMixin, BaseEstimator):
    def fit(self, frame, y=None):
        self.kinds_ = column_kinds(frame)
        continuous = [
            key for key, kind in self.kinds_.items()
            if kind == "number" and frame[key].nunique() >= 10
        ][:4]
        self.pairs_ = list(combinations(continuous, 2))
        self.centers_ = {
            key: (float(frame[key].median()), max(float(frame[key].std()), 1e-9))
            for key in continuous
        }
        return self

    def transform(self, frame):
        inputs = {}
        for index, (key, kind) in enumerate(self.kinds_.items()):
            name = f"f{index}"
            if kind == "number":
                inputs[name] = pd.to_numeric(frame[key], errors="coerce").astype(float)
            elif kind == "date":
                date = pd.to_datetime(frame[key], errors="coerce", format="mixed", utc=True).dt
                inputs.update({
                    f"{name}_year": date.year.astype(float),
                    f"{name}_month": date.month.astype(float),
                    f"{name}_day": date.day.astype(float),
                    f"{name}_weekday": date.dayofweek.astype(float),
                })
            else:
                inputs[name] = frame[key].astype("string").fillna("(missing)").astype(object)
        for index, (left, right) in enumerate(self.pairs_):
            a = (pd.to_numeric(frame[left], errors="coerce") - self.centers_[left][0]) / self.centers_[left][1]
            b = (pd.to_numeric(frame[right], errors="coerce") - self.centers_[right][0]) / self.centers_[right][1]
            inputs[f"interaction_{index}"] = a.clip(-20, 20) * b.clip(-20, 20)
        return pd.DataFrame(inputs, index=frame.index).replace([np.inf, -np.inf], np.nan)


def numeric_columns(frame):
    return list(frame.select_dtypes(include="number").columns)


def categorical_columns(frame):
    return list(frame.select_dtypes(exclude="number").columns)


def model_pipeline(model):
    return Pipeline([
        ("features", FeatureBuilder()),
        ("preprocess", ColumnTransformer([
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]), numeric_columns),
            ("category", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=16,
                                       sparse_output=False), categorical_columns),
        ])),
        ("model", model),
    ])
