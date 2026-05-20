from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import cv2
import numpy as np
from src.pipeline.run_pipeline import run_pipeline

app = FastAPI(
    title="MathGPT Backend API",
    description="Backend API for processing mathematical equation images, segmenting characters, predicting equations, and solving them.",
    version="1.0.0"
)

# Enable CORS for the UI team so they can call it from any local dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

@app.get("/")
def read_root():
    return {"message": "MathGPT API is running. Send a POST request to /predict with an image."}

@app.post("/predict")
async def predict_equation(file: UploadFile = File(...)):
    """
    Accepts an uploaded image file (PNG/JPEG) of an equation.
    Runs the full MathGPT pipeline and returns the recognized expression, solution, and bounding boxes.
    """
    try:
        # Read the uploaded file into memory
        contents = await file.read()
        
        # Convert the bytes to an OpenCV image
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "error": "Invalid image file uploaded."}
            )

        # Run the full pipeline
        result = run_pipeline(image)
        
        # Return the pipeline output
        return JSONResponse(content=result)
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "error": str(e)}
        )

if __name__ == "__main__":
    import uvicorn
    print("[Server] Starting MathGPT API on http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
