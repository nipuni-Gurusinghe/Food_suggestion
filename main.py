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

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DATASET_PATH = Path("sri_lankan_ckd_food_dataset_v2.csv")
MODEL_PATH = Path("ckd_food_model.pkl")

try:
    bundle = joblib.load(MODEL_PATH)
    pipeline = bundle['pipeline']
    label_enc = bundle['label_encoder']
    df_foods = pd.read_csv(DATASET_PATH)
    print("Resources loaded successfully.")
except Exception as e:
    print(f"Error loading resources: {e}")

FEATURE_COLS = [
    'Creatinine', 'Uric Acid', 'Calcium', 'Sodium',
    'Potassium', 'Chloride', 'Albumin', 'Total Protein'
]

def extract_labs(text):
    labs = {}
    patterns = {
        "Creatinine":    [r"Creatinine\s*[:\s]*([0-9]+\.?[0-9]*)"],
        "Uric Acid":     [r"Uric Acid\s*[:\s]*([0-9]+\.?[0-9]*)"],
        "Calcium":       [r"Calcium\s*[:\s]*([0-9]+\.?[0-9]*)"],
        "Sodium":        [r"Sodium\s*[:\s]*([0-9]+\.?[0-9]*)"],
        "Potassium":     [r"Potassium\s*[:\s]*([0-9]+\.?[0-9]*)"],
        "Chloride":      [r"Chloride\s*[:\s]*([0-9]+\.?[0-9]*)"],
        "Albumin":       [r"Albumin\s*[:\s]*([0-9]+\.?[0-9]*)"],
        "Total Protein": [r"Total Protein\s*[:\s]*([0-9]+\.?[0-9]*)"]
    }
    for key, pats in patterns.items():
        for pat in pats:
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                labs[key] = float(m.group(1))
                break
    return labs


def get_recommendations(patient_labs: dict, df: pd.DataFrame, top_n=10):
    foods = df.copy()

    # Step 1: Fill missing patient labs with dataset mean
    for col in FEATURE_COLS:
        if patient_labs.get(col) is None:
            patient_labs[col] = df[col].mean()
            print(f"WARNING: {col} missing — filled with mean {patient_labs[col]:.2f}")

    # Step 2: Fill missing food nutrient values with column means
    foods[FEATURE_COLS] = foods[FEATURE_COLS].fillna(foods[FEATURE_COLS].mean())

    # ✅ Step 3: Use ML model to predict suitability for each food row
    X_foods = foods[FEATURE_COLS]
    predicted_encoded = pipeline.predict(X_foods)
    foods['ml_prediction'] = label_enc.inverse_transform(predicted_encoded)

    # ✅ Step 4: Get probability of "Yes" class for ranking
    proba = pipeline.predict_proba(X_foods)
    yes_index = list(label_enc.classes_).index("Yes")
    foods['ml_score'] = proba[:, yes_index]  # confidence that food is CKD-suitable

    # ✅ Step 5: Boost score further based on patient's specific abnormal labs
    thresholds = {
        "Creatinine": 1.5,
        "Uric Acid": 6.0,
        "Sodium": 145.0,
        "Potassium": 5.0,
        "Chloride": 107.0,
        "Albumin": 3.5,
        "Total Protein": 6.0
    }

    foods['bonus_score'] = 0.0
    for lab, val in patient_labs.items():
        thr = thresholds.get(lab)
        if thr is None or val is None:
            continue
        if lab in ["Creatinine", "Uric Acid", "Sodium", "Potassium", "Chloride"]:
            if val > thr:  # Patient has HIGH value → prefer foods LOW in this nutrient
                foods['bonus_score'] += (thr - foods[lab]) / thr
        elif lab in ["Albumin", "Total Protein", "Calcium"]:
            if val < thr:  # Patient has LOW value → prefer foods HIGH in this nutrient
                foods['bonus_score'] += (foods[lab] - thr) / thr

    # Step 6: Final score = ML confidence + nutrient bonus
    foods['final_score'] = foods['ml_score'] + (foods['bonus_score'] * 0.3)

    # Step 7: Only return foods the ML model predicts as suitable
    suitable_foods = foods[foods['ml_prediction'] == "Yes"].copy()
    result = suitable_foods.sort_values(by='final_score', ascending=False).head(top_n)

    return result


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

    if not labs:
        raise HTTPException(status_code=422, detail="No lab values could be extracted from the PDF.")

    recs = get_recommendations(labs, df_foods)

    return {
        "extracted_labs": labs,
        "recommendations": recs[[
            'FoodName', 'Category', 'SuitableForCKD',
            'ml_prediction', 'ml_score', 'final_score'
        ]].to_dict(orient="records")
    }