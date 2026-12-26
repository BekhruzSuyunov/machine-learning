import os
import joblib
import numpy as np
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

MODEL_FILENAME = "iris_model.joblib"

# ==========================================
# 1. MODEL TRAINING LOGIC
# ==========================================
def train_model():
    print("Training the Random Forest model...")
    data = load_iris()
    X, y = data.data, data.target
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    joblib.dump(model, MODEL_FILENAME)
    print(f"Model trained and saved to {MODEL_FILENAME}")

# ==========================================
# 2. FASTAPI DEPLOYMENT LOGIC
# ==========================================
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model at application startup
    if not os.path.exists(MODEL_FILENAME):
        raise RuntimeError("Model file not found. Run the script directly to train it first.")
    
    ml_models["classifier"] = joblib.load(MODEL_FILENAME)
    print("Model successfully loaded into memory.")
    yield
    # Clean up resources on shutdown
    ml_models.clear()

app = FastAPI(
    title="ML Model Deployment API",
    lifespan=lifespan
)

class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., gt=0, description="Sepal length in cm")
    sepal_width: float = Field(..., gt=0, description="Sepal width in cm")
    petal_length: float = Field(..., gt=0, description="Petal length in cm")
    petal_width: float = Field(..., gt=0, description="Petal width in cm")

@app.post("/predict")
def predict(features: IrisFeatures):
    model = ml_models.get("classifier")
    if not model:
        raise HTTPException(status_code=500, detail="Model is not initialized.")
    
    input_data = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width
    ]])
    
    prediction = model.predict(input_data)
    target_names = ["setosa", "versicolor", "virginica"]
    
    return {
        "prediction_code": int(prediction[0]),
        "predicted_class": target_names[int(prediction[0])]
    }

# ==========================================
# 3. EXECUTION CONTROL
# ==========================================
if __name__ == "__main__":
    # 1. Train and save the model first
    train_model()
    
    # 2. Start the FastAPI server using Uvicorn
    print("Starting FastAPI server...")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)