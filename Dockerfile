# ================================
# BASE IMAGE (RINGAN & STABIL)
# ================================
FROM python:3.9-slim

# ================================
# ENVIRONMENT OPTIMIZATION
# ================================
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV TF_CPP_MIN_LOG_LEVEL=2

# Batasi thread (hemat RAM & CPU)
ENV OMP_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
ENV VECLIB_MAXIMUM_THREADS=1
ENV NUMEXPR_NUM_THREADS=1

# ================================
# WORKING DIRECTORY
# ================================
WORKDIR /app

# ================================
# INSTALL SYSTEM DEPENDENCIES (MINIMAL)
# ================================
RUN apt-get update && apt-get install -y \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# ================================
# INSTALL PYTHON DEPENDENCIES
# ================================
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ================================
# COPY PROJECT FILES
# ================================
COPY . .

# ================================
# HUGGING FACE PORT
# ================================
EXPOSE 7860

# ================================
# RUN APPLICATION
# ================================
CMD ["python", "app.py"]
