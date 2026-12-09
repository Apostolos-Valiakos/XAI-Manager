FROM tensorflow/tensorflow:2.21.0

WORKDIR /app

# System dependencies required by psycopg2, scipy, and other native packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Create and activate a virtual environment for the app's packages. It also
# sees the base image's own packages, so the TensorFlow already installed
# there meets the tensorflow requirement instead of being downloaded again;
# anything the requirements need in another version is installed in the venv.
RUN python3 -m venv --system-site-packages /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# CPU-only PyTorch first: the code never uses a GPU, and the default PyPI
# wheel pulls in several GB of CUDA libraries. The torch requirement in the
# files below is then already met, so pip keeps this build.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<3.0"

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
