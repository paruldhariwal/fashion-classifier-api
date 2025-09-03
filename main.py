from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import numpy as np
import cv2
import joblib

# Load model + scaler
mlp = joblib.load("mlp_model.pkl")
scaler = joblib.load("scaler.pkl")

# Class names
class_names = ['T-shirt/top','Trouser','Pullover','Dress','Coat',
               'Sweater','Skirt','Sneaker','Bag','Ankle boot']

app = FastAPI(title="Fashion Classifier API")

@app.get("/")
def root():
    return {"message": "Fashion Classifier API is running 🚀"}

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    # Read image
    file_bytes = await file.read()
    img_array = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)

    # Preprocess
    img = cv2.resize(img, (28, 28))
    img = cv2.bitwise_not(img)   # invert
    _, img = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY)
    img = img / 255.0
    flat = img.flatten().reshape(1, -1)
    flat = scaler.transform(flat)

    # Predict
    pred = mlp.predict(flat)[0]
    return JSONResponse({"prediction": class_names[pred]})
