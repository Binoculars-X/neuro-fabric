# SPDX-License-Identifier: MIT
# Build and run environment of hdsgpu: the public PyTorch CUDA 12.6 runtime image plus the CUDA 12.6 compiler, cuRAND headers and a host C++ compiler, so that the kernels in
# hdsgpu/cuda can be built for the GPU in the machine. Nothing else is installed; the source tree is mounted at /hds at run time (see run-hds.bat).
#   docker build -t hds-gpu .
ARG BASE=pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime
FROM ${BASE}
RUN apt-get update && apt-get install -y --no-install-recommends g++ make wget curl unzip ca-certificates && \
    wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb && \
    dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb && apt-get update && \
    apt-get install -y --no-install-recommends cuda-nvcc-12-6 cuda-cudart-dev-12-6 libcurand-dev-12-6 cuda-cccl-12-6 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --break-system-packages pytest numpy
ENV CUDA_HOME=/usr/local/cuda-12.6 PATH=/usr/local/cuda-12.6/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /hds
