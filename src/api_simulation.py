import os
import sys
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

# Setup paths to ensure we can import from src
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from model_training import build_and_train_rfe_rf, predict
    from feature_engineering import build_feature_vector
    from preprocessing import preprocess_all_epochs
    from evaluate import _generate_mock_data, _extract_features
except ImportError as e:
    print(f"Warning: Could not import necessary modules for full simulation: {e}")

app = FastAPI(
    title="Sleep Stage Classification Simulation API",
    description="API to simulate real-life sleep sensor data ingestion and model prediction.",
    version="1.0.0"
)

# Global variables to hold our mock model state
SIMULATION_MODEL = None
SIMULATION_RFE = None
IS_READY = False
SIMULATION_EPOCHS = []
SIMULATION_LABELS = []

# Validation schemas

class PredictionResponse(BaseModel):
    predicted_stage: int
    probabilities: List[float]
    confidence: float
    message: str

@app.on_event("startup")
async def startup_event():
    """
    On startup, load the persisted master model and RFE selector from disk,
    and cache the real baseline data into memory to allow realistic simulation.
    """
    global SIMULATION_MODEL, SIMULATION_RFE, IS_READY, SIMULATION_EPOCHS, SIMULATION_LABELS
    
    print("Initializing Simulation API...")
    
    proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    model_path = os.path.join(proj_root, "results", "models", "master_rf.joblib")
    rfe_path = os.path.join(proj_root, "results", "models", "master_rfe.joblib")
    
    if os.path.exists(model_path) and os.path.exists(rfe_path):
        try:
            print(f"Loading master model from: {model_path}")
            SIMULATION_MODEL = joblib.load(model_path)
            SIMULATION_RFE = joblib.load(rfe_path)
            
            print("Pre-loading real historic data for simulation...")
            from evaluate import set_eval_mode, _load_local_csv_data
            set_eval_mode("2-stage")
            raw_subjects = _load_local_csv_data(fs=100)
            
            if raw_subjects:
                for epochs, labels in raw_subjects:
                    SIMULATION_EPOCHS.extend(list(epochs))
                    SIMULATION_LABELS.extend(list(labels))
                print(f"Successfully loaded {len(SIMULATION_EPOCHS)} real epochs from data/ folder.")
            else:
                print("Warning: Could not load real data from data folder.")

            IS_READY = True
            print("Model loaded successfully. Ready for simulation.")
        except Exception as e:
            print(f"Failed to load simulation model or data: {e}")
    else:
        print(f"⚠️  Master model not found at {model_path}")
        print("Please run 'python src/train_master_model.py' first to generate the model artifacts.")
        IS_READY = False

@app.get("/health")
def health_check():
    return {"status": "ok", "model_ready": IS_READY}

@app.get("/")
def root():
    return {
        "message": "Welcome to the Sleep Classification API Simulation! "
                   "Head over to /docs to test the endpoints in the Swagger UI."
    }

@app.get("/simulate", response_model=PredictionResponse)
def simulate_prediction():
    """
    Randomly samples a REAL 30-second epoch from the local data folder and classifies it.
    """
    if not IS_READY or SIMULATION_MODEL is None:
        raise HTTPException(status_code=503, detail="Simulation model is not initialized yet.")
        
    try:
        if not SIMULATION_EPOCHS:
            raise ValueError("No real data was loaded during startup. Cannot simulate.")
            
        import random
        random_idx = random.randint(0, len(SIMULATION_EPOCHS) - 1)
        raw_signal = SIMULATION_EPOCHS[random_idx]
        true_label = SIMULATION_LABELS[random_idx]
        
        fs = 100
        epochs = raw_signal.reshape(1, -1)
        
        # Preprocess
        pp_epochs = preprocess_all_epochs(epochs, fs=fs)
        
        # Extract Features
        X_features = build_feature_vector(pp_epochs, fs=fs)
        X_features = np.nan_to_num(X_features, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Predict
        y_pred, y_proba, _ = predict(SIMULATION_MODEL, SIMULATION_RFE, X_features)
        
        predicted_stage = int(y_pred[0])
        probabilities = y_proba[0].tolist()
        confidence = float(max(probabilities))
        
        stage_names = ["Wake", "Sleep"]
        pred_str = stage_names[predicted_stage] if 0 <= predicted_stage < len(stage_names) else "Unknown"
        true_str = stage_names[true_label] if 0 <= true_label < len(stage_names) else "Unknown"
        
        return PredictionResponse(
            predicted_stage=predicted_stage,
            probabilities=probabilities,
            confidence=confidence,
            message=f"Real Data Sampled! [True Label: {true_str}] Prediction successful! Predicted Stage: {pred_str}"
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing simulated data: {str(e)}")

# (Data input endpoint removed per specification: pure simulation only)

# To run the simulation:
# uvicorn src.api_simulation:app --reload --port 8000
