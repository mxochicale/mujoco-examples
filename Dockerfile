# Use Ubuntu 24.04 as base image
FROM ubuntu:24.04

# Set non-interactive mode for apt-get
ENV DEBIAN_FRONTEND=noninteractive

# Install build dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    pkg-config \
    libgl1-mesa-dev \
    libgl1 \
    libosmesa6-dev \
    libglew-dev \
    libx11-dev \
    libxinerama-dev \
    libxcursor-dev \
    libxi-dev \
    libxrandr-dev \
    libxext-dev \
    libxfixes-dev \
    libglfw3-dev \
    patchelf \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Create repositories directory and clone MuJoCo
WORKDIR /root/repositories
RUN git clone https://github.com/google-deepmind/mujoco.git

# Build MuJoCo - disable Wayland, enable X11 only
WORKDIR /root/repositories/mujoco
RUN mkdir -p build && cd build && \
    cmake -DGLFW_BUILD_WAYLAND=OFF -DGLFW_BUILD_X11=ON .. && \
    cmake --build . --parallel $(nproc) && \
    cmake --install . --prefix /usr/local

# Verify build artifacts exist
RUN ls -la /root/repositories/mujoco/build/ && \
    ls -la /root/repositories/mujoco/build/bin/ || echo "No bin directory" && \
    ls -la /root/repositories/mujoco/build/lib/ || echo "No lib directory"

# Set environment variables
ENV MUJOCO_PATH=/root/repositories/mujoco
ENV LD_LIBRARY_PATH=/root/repositories/mujoco/build/lib:/usr/local/lib:${LD_LIBRARY_PATH}
ENV PATH=/root/repositories/mujoco/build/bin:${PATH}

# Default command
CMD ["/bin/bash"]
