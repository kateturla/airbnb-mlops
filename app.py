import pickle
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: int | None = None
    beds: int | None = None
    minimum_nights: int | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


def load_model():
    with open("/models/model.pkl", "rb") as file:
        return pickle.load(file)


@asynccontextmanager
async def lifespan(app):
    app.state.model = load_model()
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/predict")
def predict(listing: Listing):
    features = pd.DataFrame([listing.model_dump()])
    return {"price": float(app.state.model.predict(features)[0])}
