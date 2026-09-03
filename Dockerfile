FROM python:3.11-slim

WORKDIR /app

# Install system dependencies if needed (for opencv-python-headless, libglib is sometimes needed)
RUN apt-get update && apt-get install -y libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Hugging Face Docker spaces route traffic to port 7860 by default
EXPOSE 7860
ENV PORT=7860

# Run the FastAPI server
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
