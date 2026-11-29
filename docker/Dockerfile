# Python tracker + web UI (headless). The MuJoCo viewer runs on the host desktop and listens for UDP.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 v4l-utils && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir "numpy>=1.24" "opencv-python-headless>=4.8"
COPY shinai ./shinai
COPY calibration ./calibration
COPY capture ./capture
COPY ArucoPrintModels ./ArucoPrintModels
EXPOSE 8080
ENTRYPOINT ["python", "-m", "shinai", "track"]
CMD ["--source", "sbs:2", "--size", "3200x1200", "--web", "8080", "--udp", "127.0.0.1:5005", "--data-dir", "/app/data"]
