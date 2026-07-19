# CUDA devel image: vLLM/flashinfer JIT-compile CUDA kernels at runtime.
FROM nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    HF_HOME=/data/.cache/huggingface \
    TORCH_HOME=/data/.cache/torch \
    MPLCONFIGDIR=/data/.cache/matplotlib \
    TRITON_CACHE_DIR=/data/.cache/triton

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-dev \
    python3-pip \
    python3-venv \
    git \
    rsync \
    libgomp1 \
    build-essential \
    curl \
    && ln -sf /usr/bin/python3 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Base deps only in requirements.txt. Training extras (transformers/unsloth) and
# vLLM stay here: install order matters, and vLLM conflicts with the Unsloth stack.
# Pins match the known-good pod (deploy/kgqa): transformers 5.5.0, huggingface-hub 1.24.0.
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir \
    "huggingface-hub==1.24.0" \
    git+https://github.com/huggingface/transformers.git@v5.5.0
RUN pip install --no-cache-dir unsloth

RUN pip install --no-cache-dir \
    https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.2.post1/causal_conv1d-1.6.2.post1%2Bcu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
RUN pip install --no-cache-dir flash-linear-attention==0.5.0

# NOTE: QLever is NOT installed in this image. Its official image is Ubuntu 24.04
# (glibc 2.39, libicu74, boost1.83, ...) and its binaries are not ABI-compatible
# with this Ubuntu 22.04 base. Run QLever as a sidecar container instead — see
# docs/qlever_setup.md ("QLever endpoint (sidecar)").

# Isolated vLLM serving environment (conflicts with Unsloth training stack)
RUN python3 -m venv /app/venv-vllm && \
    /app/venv-vllm/bin/pip install --no-cache-dir --upgrade pip && \
    /app/venv-vllm/bin/pip install --no-cache-dir -U vllm

COPY . .

RUN mkdir -p /app/.cache/huggingface /app/.cache/torch /app/.cache/matplotlib /app/.cache/triton && \
    chgrp -R 0 /app && \
    chmod -R g=u /app

RUN ln -s /data /app/data

USER 1001

CMD ["python", "run_project.py"]
