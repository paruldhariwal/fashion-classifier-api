# Fashion Classifier API 👕👗👞

This project trains an MLP model on Fashion-MNIST and exposes it via a FastAPI endpoint.

## Endpoints
- `/` → Health check
- `/predict/` → Upload an image and get its predicted class

## Run Locally
```bash
pip install -r requirements.txt
uvicorn main:app --reload
