import pickle
from io import BytesIO
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from app import app
from train import build_pipeline, read_data, save_model, split_data


@pytest.fixture
def listing():
    return {
        "latitude": 51.5, "longitude": -0.1, "accommodates": 2,
        "bathrooms": 1.0, "bedrooms": 1, "beds": 1, "minimum_nights": 2,
        "neighbourhood_cleansed": "Centre", "property_type": "Flat",
        "room_type": "Entire home/apt",
    }


@pytest.fixture
def data(listing):
    return pd.DataFrame([
        dict(listing, listing_id=i, beds=beds, price=100 + i)
        for i in range(10) for beds in (1, None)
    ])


@patch("train.boto3.client")
def test_read_csv(client):
    csv = b"listing_id,snapshot_date,price\n1,2026-01-01,150.5\n"
    client.return_value.get_object.return_value = {"Body": BytesIO(csv)}
    result = read_data()
    client.return_value.get_object.assert_called_once_with(
        Bucket="mlops26-course-bucket", Key="prepared/listings.csv"
    )
    expected = pd.DataFrame({
        "listing_id": [1], "snapshot_date": pd.to_datetime(["2026-01-01"]), "price": [150.5]
    })
    pd.testing.assert_frame_equal(result, expected)


@patch("train.boto3.client")
def test_s3_error(client):
    error = {"Error": {"Code": "AccessDenied", "Message": "Access denied"}}
    client.return_value.get_object.side_effect = ClientError(error, "GetObject")
    with pytest.raises(ClientError, match="AccessDenied"):
        read_data()


def test_duplicates_and_groups(data):
    df = pd.concat([data, data.iloc[:2]], ignore_index=True)
    train, test, y_train, y_test = split_data(df)
    assert len(train) + len(test) == len(data)
    assert train.index.equals(y_train.index) and test.index.equals(y_test.index)
    train_ids = set(df.loc[train.index, "listing_id"])
    test_ids = set(df.loc[test.index, "listing_id"])
    assert len(train_ids) == 8 and len(test_ids) == 2
    assert train_ids.isdisjoint(test_ids)
    assert "listing_id" not in train and "price" not in train


def test_pipeline_structure():
    pipeline = build_pipeline()
    assert isinstance(pipeline, Pipeline)
    assert isinstance(pipeline["preprocessor"], ColumnTransformer)
    assert isinstance(pipeline["model"], RandomForestRegressor)
    assert pipeline["model"].random_state == 42


@pytest.fixture
def fitted(data):
    train, test, target, _ = split_data(data)
    return build_pipeline().fit(train, target), test


def test_missing_and_unknown(fitted):
    model, test = fitted
    test.loc[test.index[0], "room_type"] = "Unknown"
    test.loc[test.index[1], "room_type"] = np.nan
    transformed = model["preprocessor"].transform(test)
    assert np.isfinite(transformed).all()
    predictions = model.predict(test)
    assert predictions.shape == (len(test),)
    assert np.isfinite(predictions).all()


def test_save_load(fitted, tmp_path):
    model, test = fitted
    path = tmp_path / "model.pkl"
    save_model(model, path)
    with path.open("rb") as file:
        restored = pickle.load(file)
    np.testing.assert_array_equal(model.predict(test), restored.predict(test))


@pytest.fixture
def api():
    with patch("app.load_model") as load:
        model = load.return_value
        model.predict.return_value = [145.5]
        with TestClient(app) as client:
            yield client, model
        load.assert_called_once_with()


def test_predict(api, listing):
    client, model = api
    response = client.post("/predict", json=listing)
    assert response.status_code == 200
    assert response.json() == {"price": 145.5}
    pd.testing.assert_frame_equal(model.predict.call_args.args[0], pd.DataFrame([listing]))


def test_optional_fields(api, listing):
    client, model = api
    del listing["beds"]
    listing.update(bedrooms=None, bathrooms=None, minimum_nights=None)
    response = client.post("/predict", json=listing)
    assert response.status_code == 200
    frame = model.predict.call_args.args[0]
    assert frame[["beds", "bedrooms", "bathrooms", "minimum_nights"]].isna().all().all()


def test_invalid_request(api, listing):
    client, model = api
    listing["latitude"] = "invalid"
    assert client.post("/predict", json=listing).status_code == 422
    model.predict.assert_not_called()
