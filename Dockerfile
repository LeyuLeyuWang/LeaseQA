FROM python:3.11-slim
WORKDIR /srv/leaseqa
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr-eng tesseract-ocr-chi-sim tesseract-ocr libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml .
COPY app app
COPY ui ui
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir .
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
