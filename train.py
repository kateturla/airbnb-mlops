import pickle
from contextlib import closing

import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numeric = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
categorical = ["neighbourhood_cleansed", "property_type", "room_type"]

def read_data():
    s3 = boto3.client(
        "s3",
        endpoint_url="https://storage.yandexcloud.net",
        region_name="ru-central1",
    )
    response = s3.get_object(Bucket="mlops26-course-bucket", Key="prepared/listings.csv")
    with closing(response["Body"]) as stream:
        return pd.read_csv(stream, parse_dates=["snapshot_date"])


def split_data(df):
    df = df.drop_duplicates()
    print("После удаления дубликатов:", df.shape)
    X = df[numeric + categorical]
    y = df["price"]
    groups = df["listing_id"]

    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(split.split(X, y, groups))
    X_train, X_test = X.iloc[train].copy(), X.iloc[test].copy()
    y_train, y_test = y.iloc[train], y.iloc[test]

    train_ids = set(groups.iloc[train])
    test_ids = set(groups.iloc[test])
    assert train_ids.isdisjoint(test_ids)
    print("Обучение:", len(train), "строк,", len(train_ids), "объявлений")
    print("Тест:", len(test), "строк,", len(test_ids), "объявлений")
    print("Общих объявлений:", len(train_ids & test_ids))
    return X_train, X_test, y_train, y_test


def build_pipeline():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(random_state=42, n_jobs=2)),
    ])


def save_model(pipeline, path):
    with open(path, "wb") as file:
        pickle.dump(pipeline, file)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = split_data(read_data())
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    for name, features, target in [("Train", X_train, y_train), ("Test", X_test, y_test)]:
        pred = pipeline.predict(features)
        print(f"{name}: MAE={mean_absolute_error(target, pred):.4f}, "
              f"RMSE={root_mean_squared_error(target, pred):.4f}, "
              f"R²={r2_score(target, pred):.4f}")

    save_model(pipeline, "/models/model.pkl")
