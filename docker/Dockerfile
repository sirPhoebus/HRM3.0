FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
# Install PyTorch CPU wheels from the official index (more reliable than PyPI mirror)
RUN pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126
RUN python - <<'PY'
import nltk
try:
    nltk.download('stopwords')
except Exception as e:
    print('Warning: NLTK stopwords download failed:', e)
try:
    nltk.download('punkt')
except Exception as e:
    print('Warning: NLTK punkt download failed:', e)
PY

COPY . /app

CMD ["python", "-m", "app.main"]
