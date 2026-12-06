ARG ROCM_BUILDER_IMAGE=rocm/dev-ubuntu-24.04:7.2.4
ARG ZIG_VERSION=0.17.0
ARG ROCM_PATH=/opt/rocm
ARG GPU_ARCH=gfx900

# -----------------------------------------------------------------------------
# Stage 1: Offline HIP->HSACO + ISA audit + static musl Zig compiler stage
# ROCm toolchain exists ONLY in this builder stage and never ships at runtime.
# -----------------------------------------------------------------------------
FROM ${ROCM_BUILDER_IMAGE} AS builder

ARG ZIG_VERSION
ARG ROCM_PATH
ARG GPU_ARCH

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    python3 \
    xz-utils \
 && rm -rf /var/lib/apt/lists/* \
 && curl -fsSL "https://ziglang.org/download/${ZIG_VERSION}/zig-x86_64-linux-${ZIG_VERSION}.tar.xz" \
    | tar -xJ -C /usr/local \
 && ln -s "/usr/local/zig-x86_64-linux-${ZIG_VERSION}/zig" /usr/local/bin/zig

WORKDIR /src
COPY . .

RUN zig build test --summary all \
      -Dgpu-arch="${GPU_ARCH}" \
      -Dhipcc="${ROCM_PATH}/bin/hipcc" \
      -Dllvm-objdump="${ROCM_PATH}/llvm/bin/llvm-objdump" \
      -Dllvm-readobj="${ROCM_PATH}/llvm/bin/llvm-readobj" \
 && zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl -Dcpu=x86_64_v3 \
      -Dgpu-arch="${GPU_ARCH}" \
      -Dhipcc="${ROCM_PATH}/bin/hipcc" \
      -Dllvm-objdump="${ROCM_PATH}/llvm/bin/llvm-objdump" \
      -Dllvm-readobj="${ROCM_PATH}/llvm/bin/llvm-readobj" \
 && mkdir -p /opt/hix1/bin /opt/hix1/hsaco \
 && cp zig-out/bin/hix1 /opt/hix1/bin/hix1 \
 && cp zig-out/hsaco/*.hsaco /opt/hix1/hsaco/ \
 && chmod 0755 /opt/hix1 /opt/hix1/bin /opt/hix1/hsaco /opt/hix1/bin/hix1 \
 && chmod 0644 /opt/hix1/hsaco/*.hsaco

# -----------------------------------------------------------------------------
# Fast local distroless packaging target (docker build --target prebuilt ...)
# Packages pre-built zig-out/bin/hix1 + HSACOs into distroless/static.
# -----------------------------------------------------------------------------
FROM gcr.io/distroless/static-debian13:nonroot AS prebuilt

WORKDIR /opt/hix1
COPY --chmod=0755 zig-out/bin/hix1 /opt/hix1/bin/hix1
COPY --chmod=0755 zig-out/hsaco/ /opt/hix1/hsaco/

LABEL org.opencontainers.image.title="hix1" \
      org.opencontainers.image.description="Zero-ROCm bare-metal KFD/AQL gfx900 (Vega) LLM inference engine" \
      org.opencontainers.image.source="https://github.com/BlivionIaG/hix1"

ENV HIX1_HSACO_DIR=/opt/hix1/hsaco \
    HF_HOME=/cache/huggingface

ENTRYPOINT ["/opt/hix1/bin/hix1"]
CMD ["--help"]

# -----------------------------------------------------------------------------
# Default Stage: Distroless static runtime (ZERO ROCm userspace libs inside)
# -----------------------------------------------------------------------------
FROM gcr.io/distroless/static-debian13:nonroot AS runtime

WORKDIR /opt/hix1
COPY --from=builder /opt/hix1/ /opt/hix1/

LABEL org.opencontainers.image.title="hix1" \
      org.opencontainers.image.description="Zero-ROCm bare-metal KFD/AQL gfx900 (Vega) LLM inference engine" \
      org.opencontainers.image.source="https://github.com/BlivionIaG/hix1"

ENV HIX1_HSACO_DIR=/opt/hix1/hsaco \
    HF_HOME=/cache/huggingface

ENTRYPOINT ["/opt/hix1/bin/hix1"]
CMD ["--help"]
