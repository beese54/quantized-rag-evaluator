FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

# System dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Hugging Face model cache lives in a Docker volume so downloads persist across runs
ENV HF_HOME=/app/models \
    TRANSFORMERS_CACHE=/app/models \
    PYTHONUNBUFFERED=1

# Install Python dependencies (PyTorch already in base image)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source — data/, indexes/, mlruns/, outputs/ are volumes (not baked in)
COPY src/ src/
COPY configs/ configs/
COPY data/eval/ data/eval/
COPY run_loop.py .
COPY streamlit_app.py .
COPY pyproject.toml .

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# Phoenix UI port
EXPOSE 6006

ENTRYPOINT ["/entrypoint.sh"]
CMD ["python", "src/evaluation/run_eval.py", "--help"]
