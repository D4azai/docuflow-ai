FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml .
COPY backend/ backend/
COPY ai_engine/ ai_engine/
RUN pip install --no-cache-dir .
RUN useradd --create-home --uid 10001 appuser
USER appuser
EXPOSE 8000
CMD ["uvicorn","backend.app.main:app","--host","0.0.0.0","--port","8000"]
