FROM tensorflow/tensorflow:2.21.0

WORKDIR /app

# System dependencies required by psycopg2, scipy, and other native packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Create and activate a virtual environment to isolate app deps from the base image
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install heavy ML libraries first (cached layer — rarely changes)
COPY requirements-heavy.txt .
RUN pip install --no-cache-dir -r requirements-heavy.txt

# alibi installed separately: on Python 3.11 (this base image), numpy<2.0 is fine;
# on local Python 3.13 installs this must be done with --no-deps after the other requirements.
RUN pip install --no-cache-dir "alibi>=0.9.5,<1.0"

# Install lightweight app libraries second
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

COPY . .

EXPOSE 5000

CMD ["python", "app.py"]
