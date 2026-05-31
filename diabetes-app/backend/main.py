from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from app.routes import predict, history

app = FastAPI(title="Diabetes Prediction API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict.router, prefix="/api")
app.include_router(history.router, prefix="/api")

# Serve frontend static files
app.mount("/", StaticFiles(directory="../frontend", html=True), name="frontend")
