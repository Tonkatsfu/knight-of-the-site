FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY shared/ shared/
COPY tier2_cloud/ tier2_cloud/
COPY models/ models/
COPY scripts/ scripts/

# Pre-fetch the UCI dataset and train tier2_v1.joblib at image build time for fast cold starts.
RUN python scripts/bootstrap_cloud.py

EXPOSE 8000

CMD ["sh", "-c", "python scripts/bootstrap_cloud.py && uvicorn tier2_cloud.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
