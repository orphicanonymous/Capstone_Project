from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import shutil, uuid, os, torch
from pipeline import run_pipeline

app = FastAPI(title="Deep Trace API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

os.makedirs("static/heatmaps", exist_ok=True)
os.makedirs("tmp", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

ALLOWED = {".mp4", ".avi", ".mov", ".mkv", ".wav", ".mp3"}

@app.get("/")
def root():
    return {"message": "Deep Trace API is running"}

@app.get("/health")
def health():
    return {"status": "ok", "gpu": torch.cuda.is_available()}

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[-1].lower()
    if ext not in ALLOWED:
        raise HTTPException(status_code=400, detail=f"Unsupported file: {ext}")
    file_id   = str(uuid.uuid4())
    temp_path = f"tmp/{file_id}{ext}"
    with open(temp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        result = run_pipeline(temp_path, file_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
    return result

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
