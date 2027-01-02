# Une seule image pour l'interface, l'API et le bot.
FROM python:3.11-slim

RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY requirements.lock .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock

COPY . .
RUN mkdir -p data /cache && chown -R app:app data /cache
USER app

ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 HF_HOME=/cache
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
