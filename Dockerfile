FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --system --uid 10001 aegoria \
    && mkdir /state && chown aegoria /state
COPY drift_detector ./drift_detector
COPY run_aegoria_demo.py .
# a private checkout has folders only its owner can open, and COPY keeps that
RUN chmod -R a+rX /app
USER aegoria
# what the model has learned. mount a volume here to keep it
ENV AEGORIA_AI_STATE=/state PYTHONUNBUFFERED=1
VOLUME /state
EXPOSE 5001
HEALTHCHECK --interval=5s --timeout=3s --retries=20 \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:5001/health', timeout=2)"
CMD ["python", "-m", "uvicorn", "drift_detector.api_server:app", "--host", "0.0.0.0", "--port", "5001"]
