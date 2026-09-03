from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import cv2
import numpy as np
import gradio as gr

try:
    import spaces
except ImportError:
    class DummySpaces:
        def GPU(self, func=None, **kwargs):
            if func is None:
                return lambda f: f
            return func
    spaces = DummySpaces()

@spaces.GPU
def dummy_gpu_function():
    pass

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

@app.get("/health")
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

import os
from fastapi.staticfiles import StaticFiles

ui_dist = os.path.join(os.path.dirname(__file__), "UI", "dist")
if os.path.exists(ui_dist):
    app.mount("/", StaticFiles(directory=ui_dist, html=True), name="ui")

# Hugging Face Spaces requires a Gradio app to be the entrypoint.
# We mount a dummy Gradio app onto our FastAPI app.
demo = gr.Blocks()
with demo:
    gr.Markdown("# MathGPT Backend API is Running!")
    gr.Markdown("Please visit the main interface at `/` to use the application.")

app = gr.mount_gradio_app(app, demo, path="/gradio")


