# The 4DCodeBench sim-base image (harness/base/Dockerfile @6c466be) on ROCm 7.2 for AMD Instinct
# MI300-series GPUs (gfx942).
# Only PyTorch moves to ROCm. Blender 5.2's Cycles HIP takes RDNA cards only, so Cycles, Taichi and
# Warp run on the CPU. Built from the pinned checkout; the upstream agent Dockerfile builds on it:
#   docker build -t 4dcb/sim-base:dev -f <this file> <checkout>
FROM rocm/dev-ubuntu-24.04:7.2.4-complete

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:/opt/blender:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    ffmpeg \
    curl \
    xz-utils \
    ca-certificates \
    libgl1 \
    libglx-mesa0 \
    libegl1 \
    libgles2 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    libxkbcommon0 \
    libxkbcommon-x11-0 \
    libxfixes3 \
    libxi6 \
    libxxf86vm1 \
    libxcursor1 \
    libxinerama1 \
    libxrandr2 \
    libvulkan1 \
    mesa-vulkan-drivers \
    imagemagick \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL "https://github.com/astral-sh/python-build-standalone/releases/download/20260901/cpython-3.13.15%2B20260901-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz" \
    | tar -xz -C /opt && ln -sf /opt/python/bin/python3.13 /usr/local/bin/python3

RUN mkdir -p /opt/blender && \
    curl -fsSL -H "User-Agent: Mozilla/5.0" \
    https://download.blender.org/release/Blender5.2/blender-5.2.0-linux-x64.tar.xz \
    | tar -xJ -C /opt/blender --strip-components=1

# torch first from the ROCm index, so the PyPI install below does not pull the CUDA build
RUN python3 -m venv /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir --upgrade pip && \
    /opt/venv/bin/pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/rocm7.2 && \
    /opt/venv/bin/pip install --no-cache-dir bpy==5.2.0 torch==2.13.0+rocm7.2 scipy==1.18.0 trimesh==5.0.0 \
        pillow==11.3.0 taichi==1.7.4 warp-lang==1.17.0 \
        --extra-index-url https://download.pytorch.org/whl/rocm7.2

WORKDIR /workspace
