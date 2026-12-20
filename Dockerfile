FROM python:3.11-slim

WORKDIR /app

# Python environment
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install dependencies
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY app.py .

# Copy trained recommendation model
COPY models/ ./models/

# Create non-root user
RUN useradd --create-home appuser

USER appuser

# Application port
EXPOSE 8000

# Start FastAPI application
CMD ["uvicorn", "app:app", \
     "--host", "0.0.0.0", \
     "--port", "8000"]
