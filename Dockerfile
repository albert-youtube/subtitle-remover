# Use official Python image
FROM python:3.9-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    PORT=8765

# Set work directory
WORKDIR /app

# Install system dependencies (FFmpeg and OpenCV requirements)
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg libsm6 libxext6 libgl1 && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt /app/
# Add gunicorn for production serving
RUN pip install --no-cache-dir gunicorn
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download LaMa AI model so it doesn't download on every startup
RUN python -c "from iopaint.download import download_model; download_model('lama')" || true

# Copy local code to the container
COPY . /app/

# Create a directory for jobs
RUN mkdir -p /app/jobs && chmod 777 /app/jobs

# Expose port
EXPOSE 8765

# Command to run on container start (1 worker, 4 threads to prevent memory overload but handle concurrent users)
CMD exec gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 600 server:app
