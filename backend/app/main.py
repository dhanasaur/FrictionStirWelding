from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router
import os

app = FastAPI(
    title="FSW UTS Predictor API",
    description="Predict Ultimate Tensile Strength from FSW microstructure images.",
    version="1.0.0"
)

# CORS Configuration
# Allow origins can be configured via env var, defaulting to everything for dev convenience or specific frontend
origins = [
    "http://localhost:5173", # Vite default
    "http://127.0.0.1:5173",
    os.getenv("FRONTEND_URL", "*")
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
