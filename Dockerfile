FROM python:3.10-slim

WORKDIR /app

# Install system dependencies with active Debian Bookworm mirrors
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . /app

EXPOSE 8080

CMD ["python3", "app.py"]