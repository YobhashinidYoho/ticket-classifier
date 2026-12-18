from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, field_validator

app = FastAPI(title = "Support Ticket Classifier")

MODEL_DIR = Path(__file__).parent / "models"
category_model = joblib.load(MODEL_DIR / "baseline_category.joblib")
priority_model = joblib.load(MODEL_DIR / "baseline_priority.joblib")

class Ticket(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, value):
        if not value.strip():
            raise ValueError("text must not be empty")
        return value.strip()

class BatchRequest(BaseModel):
    tickets: list[Ticket]

def classify(text):
    text = text.lower()
    cat_probs = category_model.predict_proba([text])[0]
    pri_probs = priority_model.predict_proba([text])[0]
    return {
        "category" : category_model.classes_[cat_probs.argmax()],
        "priority" : priority_model.classes_[pri_probs.argmax()],
        "confidence" : round(float(cat_probs.max()), 2)
    }

@app.get("/health")
def health():
    return {"status" : "ok"}

@app.post("/predict")
def predict(ticket : Ticket):
    return classify(ticket.text)

@app.post("/predict-batch")
def predict_batch(batch : BatchRequest):
    return [classify(t.text) for t in batch.tickets]