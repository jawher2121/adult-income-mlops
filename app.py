"""Expose the saved Adult Income model over HTTP."""

import logging

from fastapi import FastAPI, HTTPException
from model_pipeline import load_model, predict_income
from pydantic import BaseModel, ConfigDict, Field

LOGGER = logging.getLogger("uvicorn.error")
EXAMPLE = {
    "age": 39,
    "education_num": 13,
    "capital_gain": 2174,
    "capital_loss": 0,
    "hours_per_week": 40,
    "workclass": "State-gov",
    "occupation": "Adm-clerical",
}
app = FastAPI(title="Adult Income Classification")


class CensusInput(BaseModel):
    model_config = ConfigDict(
        allow_inf_nan=False, extra="forbid", json_schema_extra={"examples": [EXAMPLE]}
    )

    age: int = Field(ge=17, le=100)
    education_num: int = Field(ge=1, le=16)
    capital_gain: float = Field(ge=0)
    capital_loss: float = Field(ge=0)
    hours_per_week: int = Field(ge=1, le=99)
    workclass: str = Field(min_length=1)
    occupation: str = Field(min_length=1)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post(
    "/predict",
    responses={
        503: {"description": "The saved model is unavailable"},
        500: {"description": "The model could not make a prediction"},
    },
)
def predict(data: CensusInput):
    try:
        model = load_model()
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Saved model not found. Run python main.py train first.",
        ) from None
    except Exception:
        LOGGER.exception("Could not load the saved Adult Income model")
        raise HTTPException(
            status_code=503,
            detail="Saved model could not be loaded. Check the server logs and retrain.",
        ) from None

    try:
        return predict_income(model, data.model_dump())
    except Exception:
        LOGGER.exception("Adult Income prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the server logs.",
        ) from None
