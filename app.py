import gradio as gr
import spaces
import cv2
import numpy as np
from src.pipeline.run_pipeline import run_pipeline

@spaces.GPU
def predict_equation(image_numpy):
    """
    Core backend logic wrapped in @spaces.GPU for Hugging Face ZeroGPU.
    Accepts an image and returns a JSON dictionary.
    """
    if image_numpy is None:
        return {"status": "error", "error": "No image provided."}
        
    try:
        # The image comes in as RGB from Gradio, OpenCV pipeline expects BGR
        image_bgr = cv2.cvtColor(image_numpy, cv2.COLOR_RGB2BGR)
        
        # Run the MathGPT pipeline
        result = run_pipeline(image_bgr)
        
        return result
    except Exception as e:
        return {"status": "error", "error": str(e)}

# Create the Gradio interface
# This automatically exposes an API at `/api/predict` that the React frontend will call.
demo = gr.Interface(
    fn=predict_equation,
    inputs=gr.Image(type="numpy"),
    outputs=gr.JSON(),
    title="MathGPT Backend API",
    description="This is the ZeroGPU backend API. It is designed to be called by the MathGPT React frontend on Vercel."
)

if __name__ == "__main__":
    demo.launch()
