from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from astra import __version__
from astra.api.routes import router

app = FastAPI(
    title="Astra",
    description="Autonomous Offline AI Response System — FastAPI backend",
    version=__version__,
)
app.include_router(router, prefix="")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict:
    return {
        "name": "Astra",
        "version": __version__,
        "docs": "/docs",
        "endpoints": ["/health", "/analyze", "/analyze/json", "/explain", "/agents/status"],
    }
