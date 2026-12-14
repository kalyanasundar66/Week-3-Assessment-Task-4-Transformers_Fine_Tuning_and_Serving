
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# Project model location
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "distilbert_finetuned"

app = FastAPI(
    title="DistilBERT Text Classification API",
    description="Predicts one of four text categories using a fine-tuned DistilBERT model.",
    version="1.0.0"
)

# Load model and tokenizer once when the API starts
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_PATH))
model.eval()


class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to classify")


class PredictionResponse(BaseModel):
    text: str
    label: str
    confidence: float


@app.get("/")
def home():
    return {"message": "DistilBERT API is running!"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):

    # min_length=1 rejects an empty string; strip() also catches whitespace-only input.
    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=422,
            detail="Text cannot be empty."
        )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256,
        return_token_type_ids=False
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)

    predicted_id = torch.argmax(probabilities, dim=1).item()
    confidence = probabilities[0][predicted_id].item()

    label = model.config.id2label[predicted_id]

    return PredictionResponse(
        text=text,
        label=label,
        confidence=round(confidence, 4)
    )