FROM python:3.11-slim
 
# System deps for opencv-python-headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*
 
RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    opencv-python-headless==4.10.0.84
 
WORKDIR /app
COPY solution.py .
 
# Unbuffered stdout so progress shows up in submission logs
ENV PYTHONUNBUFFERED=1
 
# -u is redundant with PYTHONUNBUFFERED but belt-and-suspenders: if Codabench's
# runtime somehow strips env vars, -u still guarantees unbuffered I/O.
CMD ["python", "-u", "solution.py"]

