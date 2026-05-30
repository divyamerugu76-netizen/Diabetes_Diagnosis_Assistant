"""
Diabetic Patient Clustering — FastAPI Application
--------------------------------------------------
Run:
    uvicorn main:app --reload

Endpoints:
    GET  /          — Dashboard HTML page
    GET  /health    — liveness check
    POST /train     — upload CSV + run GridSearchCV
    GET  /clusters  — cluster labels for every row
    GET  /plot      — PCA scatter plot as PNG
    GET  /patients  — fetch all patients from Supabase
    POST /patients  — save a new patient to Supabase
"""

import io
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
from supabase import create_client, Client
from dotenv import load_dotenv

from src.preprocessing import preprocess_dataframe
from src.pipeline import build_pipeline, get_param_grid
from src.train import run_grid_search
from src.evaluate import get_results

# ---------------------------------------------------------------------------
# Load env + Supabase client
# ---------------------------------------------------------------------------

load_dotenv()

SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY: str = os.getenv("SUPABASE_KEY", "")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise RuntimeError("SUPABASE_URL and SUPABASE_KEY must be set in .env")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Diabetic Clustering API",
    description="DBSCAN + PCA clustering on the diabetic patient dataset.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory state
_state: dict = {
    "grid":   None,
    "df":     None,
    "labels": None,
    "pca_x":  None,
}

# ---------------------------------------------------------------------------
# Response / Request schemas
# ---------------------------------------------------------------------------

class TrainResponse(BaseModel):
    best_params: dict
    best_score: float
    n_clusters: int
    n_noise_points: int


class ClusterResponse(BaseModel):
    labels: list[int]
    n_clusters: int
    n_noise_points: int


class PatientIn(BaseModel):
    age: int
    bmi: float
    glucose: float
    hba1c: float
    bp: int
    familyhistory: int = 0       # 0 / 1 / 2
    activity: str = "active"     # active / moderate / sedentary
    insulin: int = 0             # 0 / 1 / 2


class PatientOut(PatientIn):
    id: int
    created_at: str | None = None

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def dashboard():
    """Serve the HTML dashboard."""
    html_path = os.path.join(os.path.dirname(__file__), "index.html")
    if not os.path.exists(html_path):
        raise HTTPException(status_code=404, detail="index.html not found next to main.py")
    return FileResponse(html_path, media_type="text/html")


@app.get("/health", tags=["Utility"])
def health():
    """Liveness check — also verifies Supabase connectivity."""
    try:
        supabase.table("patients").select("id").limit(1).execute()
        db_status = "connected"
    except Exception as e:
        db_status = f"error: {e}"
    return {"status": "ok", "supabase": db_status}


# ── Supabase patient endpoints ─────────────────────────────────────────────

@app.get("/patients", response_model=list[PatientOut], tags=["Patients"])
def get_patients():
    """Fetch all patients from Supabase."""
    try:
        response = supabase.table("patients").select("*").order("id").execute()
        return response.data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch patients: {e}")


@app.post("/patients", response_model=PatientOut, status_code=201, tags=["Patients"])
def create_patient(patient: PatientIn):
    """Save a new patient record to Supabase."""
    try:
        response = supabase.table("patients").insert(patient.model_dump()).execute()
        if not response.data:
            raise HTTPException(status_code=500, detail="Insert returned no data")
        return response.data[0]
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save patient: {e}")


@app.delete("/patients/{patient_id}", tags=["Patients"])
def delete_patient(patient_id: int):
    """Delete a patient record from Supabase by ID."""
    try:
        supabase.table("patients").delete().eq("id", patient_id).execute()
        return {"deleted": patient_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete patient: {e}")


# ── ML pipeline endpoints ──────────────────────────────────────────────────

@app.post("/train", response_model=TrainResponse, tags=["Pipeline"])
async def train(file: UploadFile = File(None, description="Upload CSV — or omit to use patients from Supabase")):
    """
    Train the DBSCAN clustering model.

    - If a CSV file is uploaded it is used as-is.
    - If no file is uploaded the patients table from Supabase is used instead.
    """
    if file is not None:
        if not file.filename.endswith(".csv"):
            raise HTTPException(status_code=400, detail="Only .csv files are accepted.")
        contents = await file.read()
        try:
            raw_df = pd.read_csv(io.BytesIO(contents))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}")
    else:
        # Pull from Supabase
        try:
            response = supabase.table("patients").select("*").execute()
            if not response.data:
                raise HTTPException(status_code=400, detail="No patient records found in Supabase.")
            raw_df = pd.DataFrame(response.data)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to load patients from Supabase: {e}")

    # Preprocess + train
    df = preprocess_dataframe(raw_df)

    grid   = run_grid_search(build_pipeline(), get_param_grid(), df)
    best   = grid.best_estimator_
    scaled = best.named_steps["scaler"].transform(df)
    pca_x  = best.named_steps["pca"].transform(scaled)
    labels = best.named_steps["DBSCAN"].fit_predict(pca_x)

    _state.update(grid=grid, df=df, labels=labels, pca_x=pca_x)

    os.makedirs("outputs", exist_ok=True)

    results    = get_results(grid)
    n_clusters = int(len(np.unique(labels[labels != -1])))
    n_noise    = int(np.sum(labels == -1))

    return TrainResponse(
        best_params=results["best_params"],
        best_score=round(results["best_score"], 4),
        n_clusters=n_clusters,
        n_noise_points=n_noise,
    )


@app.get("/clusters", response_model=ClusterResponse, tags=["Results"])
def clusters():
    """Return cluster label for every row. Must call POST /train first."""
    _require_trained()
    labels     = _state["labels"]
    n_clusters = int(len(np.unique(labels[labels != -1])))
    n_noise    = int(np.sum(labels == -1))
    return ClusterResponse(labels=labels.tolist(), n_clusters=n_clusters, n_noise_points=n_noise)


@app.get("/plot", tags=["Results"])
def plot():
    """Return a PNG scatter plot of clusters on PCA components 1 & 2."""
    _require_trained()

    pca_x  = _state["pca_x"]
    labels = _state["labels"]

    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(pca_x[:, 0], pca_x[:, 1], c=labels, cmap="viridis", s=50, alpha=0.7)
    ax.set_title("DBSCAN Clustering Results (PCA-reduced Data)", fontsize=14)
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    fig.colorbar(sc, ax=ax, label="Cluster Label")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_trained():
    if _state["grid"] is None:
        raise HTTPException(
            status_code=400,
            detail="Model not trained yet. Call POST /train first."
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)