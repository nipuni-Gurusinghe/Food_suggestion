import io
import re
import joblib
import pandas as pd
import numpy as np
import pdfplumber
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

app = FastAPI(title="CKD Food Recommendation API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Constants
DATASET_PATH = Path("sri_lankan_ckd_food_dataset_v2.csv")
MODEL_PATH = Path("ckd_food_model.pkl")

# Load Resources
try:
    bundle = joblib.load(MODEL_PATH)
    df_foods = pd.read_csv(DATASET_PATH)
    print("Resources loaded successfully.")
except Exception as e:
    print(f"Error loading resources: {e}")

def extract_labs(text):
    labs = {}
    patterns = {
        "Creatinine": [r"Creatinine\s*[:\s]*([0-9]+\.?[0-9]*)"],
        "Uric Acid": [r"Uric Acid\s*[:\s]*([0-9]+\.?[0-9]*)"],
        "Calcium": [r"Calcium\s*[:\s]*([0-9]+\.?[0-9]*)"],
        "Sodium": [r"Sodium\s*[:\s]*([0-9]+\.?[0-9]*)"],
        "Potassium": [r"Potassium\s*[:\s]*([0-9]+\.?[0-9]*)"],
        "Chloride": [r"Chloride\s*[:\s]*([0-9]+\.?[0-9]*)"],
        "Albumin": [r"Albumin\s*[:\s]*([0-9]+\.?[0-9]*)"],
        "Total Protein": [r"Total Protein\s*[:\s]*([0-9]+\.?[0-9]*)"]
    }
    for key, pats in patterns.items():
        for pat in pats:
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                labs[key] = float(m.group(1))
                break
    return labs

def get_recommendations(patient_labs, df, top_n=10):
    foods = df.copy()
    feature_cols = ['Creatinine', 'Uric Acid', 'Calcium', 'Sodium', 'Potassium', 'Chloride', 'Albumin', 'Total Protein']
    
    # Fill missing lab values with dataset means
    for col in feature_cols:
        if patient_labs.get(col) is None:
            patient_labs[col] = df[col].mean()

    # Simple Scoring Logic (simplified from your script)
    thresholds = {"Creatinine": 1.5, "Uric Acid": 6.0, "Sodium": 145.0, "Potassium": 5.0}
    foods['score'] = 0.0
    for lab, val in patient_labs.items():
        if lab in thresholds and val > thresholds[lab]:
            foods['score'] += (thresholds[lab] - foods[lab]) / thresholds[lab]
            
    foods['suit_yes'] = (foods['SuitableForCKD'] == "Yes").astype(float)
    foods['score'] += foods['suit_yes'] * 0.5
    
    return foods.sort_values(by='score', ascending=False).head(top_n)

@app.post("/recommend")
async def recommend(file: UploadFile = File(...)):
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Please upload a PDF.")

    pdf_bytes = await file.read()
    text = ""
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            text += (page.extract_text() or "") + " "

    labs = extract_labs(text)
    recs = get_recommendations(labs, df_foods)
    
    return {
        "extracted_labs": labs,
        "recommendations": recs[['FoodName', 'Category', 'SuitableForCKD', 'score']].to_dict(orient="records")
    }