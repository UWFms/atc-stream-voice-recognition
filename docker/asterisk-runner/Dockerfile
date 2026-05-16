FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1
ENV PYTHONUTF8=1

WORKDIR /app

RUN pip install --no-cache-dir websocket-client

COPY docker/asterisk-runner/run_demo.py /app/run_demo.py

CMD ["python", "/app/run_demo.py"]
