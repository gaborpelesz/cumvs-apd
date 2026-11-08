# Build environment for cuda-multi-view-stereo.
#
#   docker build -t production-apd-mvs .
#   docker build --build-arg CUDA_ARCH=86 -t production-apd-mvs:sm86 .
#   docker run --rm --gpus all -v /data:/data production-apd-mvs \
#       app_patch_match_mvs /data/inputs/pipes --output-directory=/data/out
#
# Every downloaded dependency is pinned: the CUDA base image by digest, the
# Ubuntu archive by snapshot date, Eigen and OpenCV by commit. The toolchain
# (CUDA 12.8.1 on Ubuntu 24.04, clang 18 as host compiler, OpenCV 4.12.0,
# Eigen 3.4.0, VTK 9.1 from the archive) is the one the comparison methods
# are built with, so a toolchain difference cannot explain a result gap.

# nvidia/cuda:12.8.1-devel-ubuntu24.04
FROM nvidia/cuda@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66 AS base

ENV DEBIAN_FRONTEND=noninteractive

# Ubuntu archive snapshot (https://snapshot.ubuntu.com). Changing it is the
# only way the distribution packages below change.
ARG UBUNTU_SNAPSHOT=20261101T000000Z

RUN apt-get update --snapshot ${UBUNTU_SNAPSHOT} \
 && apt-get install -y --no-install-recommends --snapshot ${UBUNTU_SNAPSHOT} \
    build-essential \
    cmake \
    ninja-build \
    clang-18 \
    libomp-18-dev \
    libqt5opengl5-dev \
    libvtk9-dev \
    git \
    ca-certificates \
 && apt-get clean && rm -rf /var/lib/apt/lists/*

FROM base AS deps

# CUDA target of OpenCV's own device code (it must match the GPU the image
# runs on; OpenCV cannot detect a GPU during `docker build`).
ARG CUDA_ARCH=120

ARG EIGEN_COMMIT=3147391d946bb4b6c68edd901f2add6ac1f31f8c
# 4.12.0
ARG OPENCV_COMMIT=49486f61fb25722cbcf586b7f4320921d46fb38e
# 4.12.0
ARG OPENCV_CONTRIB_COMMIT=d943e1d61c8bc556a13783e1546ee7c1a9e0b1cf

WORKDIR /deps/eigen
RUN git init -q . \
 && git fetch -q --depth 1 https://gitlab.com/libeigen/eigen.git ${EIGEN_COMMIT} \
 && git checkout -q FETCH_HEAD \
 && cmake -Bbuild -GNinja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/deps/install \
      -DCMAKE_C_COMPILER=clang-18 \
      -DCMAKE_CXX_COMPILER=clang++-18 \
      -DBUILD_TESTING=OFF \
 && cmake --install build

WORKDIR /deps/opencv_contrib
RUN git init -q . \
 && git fetch -q --depth 1 https://github.com/opencv/opencv_contrib.git ${OPENCV_CONTRIB_COMMIT} \
 && git checkout -q FETCH_HEAD

# OpenCV with the contrib CUDA device layer (cudev) and Viz (VTK), the modules
# cuda-multi-view-stereo needs.
WORKDIR /deps/opencv
RUN git init -q . \
 && git fetch -q --depth 1 https://github.com/opencv/opencv.git ${OPENCV_COMMIT} \
 && git checkout -q FETCH_HEAD \
 && cmake -Bbuild -GNinja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/deps/install \
      -DCMAKE_C_COMPILER=clang-18 \
      -DCMAKE_CXX_COMPILER=clang++-18 \
      -DOPENCV_EXTRA_MODULES_PATH=/deps/opencv_contrib/modules \
      -DBUILD_LIST=core,imgcodecs,imgproc,calib3d,cudev,highgui,viz \
      -DCUDA_ARCH_BIN=${CUDA_ARCH} \
      -DCUDA_ARCH_PTX= \
      -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH} \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
      -DCMAKE_CUDA_HOST_COMPILER=clang++-18 \
      -DBUILD_SHARED_LIBS=OFF \
      -DBUILD_TESTS=OFF \
      -DWITH_CUDA=ON \
      -DWITH_VTK=ON \
      -DBUILD_PERF_TESTS=OFF \
      -DBUILD_EXAMPLES=OFF \
      -DBUILD_DOCS=OFF \
      -DBUILD_opencv_apps=OFF \
      -DBUILD_PROTOBUF=OFF \
      -DWITH_ADE=OFF \
 && cmake --build build \
 && cmake --install build

FROM base AS build

# CUDA target of cuda-multi-view-stereo (120 = Blackwell, e.g. RTX 50xx).
ARG CUDA_ARCH=120

# Phase timer (src/bench_timer.h). 1 compiles it in; it stays silent unless
# MVS_BENCH_PHASES=1 is set at run time. 0 compiles every BENCH_* macro out.
ARG BENCH_PHASES=1

COPY --link --from=deps /deps/install /deps/install
ENV Eigen3_DIR=/deps/install/share/eigen3/cmake/
ENV OpenCV_DIR=/deps/install/lib/cmake/opencv4/

COPY . /src/cuda-multi-view-stereo
WORKDIR /src/cuda-multi-view-stereo
RUN cmake -Bbuild -GNinja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=clang-18 \
      -DCMAKE_CXX_COMPILER=clang++-18 \
      -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH} \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
      -DCMAKE_CUDA_HOST_COMPILER=clang++-18 \
      -DCMAKE_CXX_FLAGS=-DBENCH_PHASES=${BENCH_PHASES} \
      -DCMAKE_CUDA_FLAGS=-DBENCH_PHASES=${BENCH_PHASES} \
 && cmake --build build \
 && install -m 0755 build/samples/app_initialize_ETH3D build/samples/app_patch_match_mvs /usr/local/bin/

WORKDIR /
