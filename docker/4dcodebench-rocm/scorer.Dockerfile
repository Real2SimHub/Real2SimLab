# The 4DCodeBench scorer image (harness/scorer/Dockerfile @6c466be) on ROCm 7.2 for AMD Instinct
# MI300-series GPUs (gfx942). Built from the pinned checkout like the upstream file
# (docs/benchmarks/fourdcodebench.md, "AMD GPUs (ROCm)"):
#   docker build -t 4dcb/scorer:dev -f <this file> <checkout>
FROM ubuntu:24.04 AS vdb
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git cmake make g++ libtbb-dev libblosc-dev libboost-iostreams-dev zlib1g-dev
RUN git clone --depth 1 --branch v13.0.0 https://github.com/AcademySoftwareFoundation/openvdb.git /src && \
    cmake -S /src -B /build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/openvdb \
        -DOPENVDB_BUILD_BINARIES=OFF -DOPENVDB_CORE_STATIC=OFF -DUSE_EXPLICIT_INSTANTIATION=OFF && \
    cmake --build /build -j4 && cmake --install /build
COPY scorer/vdb.cpp /vdb.cpp
RUN g++ -O2 -std=c++17 /vdb.cpp -I/opt/openvdb/include -L/opt/openvdb/lib \
    -Wl,-rpath,/opt/openvdb/lib -lopenvdb -ltbb -o /opt/openvdb/scorer-vdb

FROM rocm/dev-ubuntu-24.04:7.2.4-complete

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PATH="/usr/local/bin:$PATH" \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTORCH_ROCM_ARCH=gfx942 \
    GPU_ARCHS=gfx942

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-dev python3-pip python-is-python3 \
    ffmpeg \
    libgl1 \
    libglx-mesa0 \
    libopengl0 \
    libgomp1 \
    libspatialindex-dev \
    ca-certificates \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch==2.13.0 torchvision==0.28.0 \
    --index-url https://download.pytorch.org/whl/rocm7.2

# requirements-cuda.txt with the ROCm forks of nvdiffrast and FlexGEMM; pytorch3d stays at its pin
# and is hipified by torch's extension build.
COPY harness/scorer/requirements*.txt /tmp/requirements/
RUN sed -i \
    -e 's#^nvdiffrast @ .*#nvdiffrast @ git+https://github.com/ZJLi2013/nvdiffrast@11e84cc#' \
    -e 's#^flex-gemm @ .*#flex-gemm @ git+https://github.com/ZJLi2013/FlexGEMM@c8939d6#' \
    /tmp/requirements/requirements-cuda.txt && \
    pip install --no-cache-dir -r /tmp/requirements/requirements.txt && \
    FORCE_CUDA=1 MAX_JOBS=16 pip install --no-cache-dir --no-build-isolation \
        -r /tmp/requirements/requirements-cuda.txt && \
    pip install --no-cache-dir --no-deps -r /tmp/requirements/requirements-nodeps.txt

RUN apt-get update && apt-get install -y --no-install-recommends \
    libtbb12 libblosc1 libboost-iostreams1.83.0 && rm -rf /var/lib/apt/lists/*
COPY --from=vdb /opt/openvdb /opt/openvdb
RUN ln -s /opt/openvdb/scorer-vdb /usr/local/bin/scorer-vdb

COPY config /opt/4dcb/config
COPY scorer /opt/4dcb/scorer
COPY visualizer /opt/4dcb/visualizer
ENV PYTHONPATH=/opt/4dcb
ENV HF_HOME=/tmp/hf-home \
    XDG_CACHE_HOME=/tmp/xdg-cache \
    TORCH_HOME=/tmp/torch-home \
    MPLCONFIGDIR=/tmp/mpl \
    TRITON_CACHE_DIR=/tmp/triton \
    FLEX_GEMM_AUTOTUNE_CACHE_PATH=/tmp/flex_gemm/autotune_cache.json

WORKDIR /workspace

ENTRYPOINT ["python", "-m", "scorer"]
