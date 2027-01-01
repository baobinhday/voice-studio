# syntax=docker/dockerfile:1
# Build from the repository root: docker build -f packages/studio-engine/Dockerfile .

FROM rust:1-trixie AS engine-build
WORKDIR /src
COPY packages/studio-engine ./
# Seed TLS randomness from the kernel. AWS-LC's default, CPU timing jitter, aborts the whole
# engine when the clock looks too regular, which happens on emulated ARM64.
ENV AWS_LC_SYS_NO_JITTER_ENTROPY=1
RUN cargo build --release --locked

FROM rust:1-trixie AS workers-build
RUN apt-get update \
    && apt-get install -y --no-install-recommends clang cmake libclang-dev \
    && rm -rf /var/lib/apt/lists/*
# whisper.cpp tunes itself to the build machine by default, which crashes on other CPUs.
# Target AVX2 (Intel Haswell / AMD Zen and later) for both whisper.cpp and llama.cpp instead.
# On ARM64 the x86 options are ignored and GGML_NATIVE=OFF selects the ARMv8-A baseline.
ENV GGML_NATIVE=OFF \
    GGML_SSE42=ON GGML_AVX=ON GGML_AVX2=ON GGML_BMI2=ON GGML_FMA=ON GGML_F16C=ON
WORKDIR /src
COPY packages/native-worker ./
RUN cargo build --release --locked

# VieNeu v3 Turbo q8. A stage of its own: its dependencies change independently of the others.
FROM rust:1-trixie AS vieneu-build
WORKDIR /src
COPY packages/native-worker ./native-worker
COPY packages/vieneu-worker ./vieneu-worker
RUN cargo build --release --locked --manifest-path vieneu-worker/Cargo.toml

# Vietnamese phonemizer. Upstream has no prebuilt ARM64 library with the C ABI the workers load.
FROM rust:1-trixie AS g2p-build
WORKDIR /src
ADD https://github.com/pnnbao97/sea-g2p.git#3c5acd8135d64c4ce62ebe965c70c67fd9d01d1c ./
RUN cargo build --release --locked --lib --no-default-features --features capi

FROM debian:trixie-slim
# g++ and make: some Python drivers (Orpheus, for one) build llama-cpp-python when first installed.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl espeak-ng ffmpeg g++ git libgomp1 libsndfile1 make tini \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 1000 --home-dir /data --create-home --shell /usr/sbin/nologin studio

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/
COPY --from=engine-build /src/target/release/voice-studio-engine /usr/local/bin/
COPY --from=workers-build \
    /src/target/release/vs-worker-gguf \
    /src/target/release/vs-worker-onnx \
    /src/target/release/vs-worker-tinyasr \
    /src/target/release/vs-worker-whisper \
    /opt/voice-studio/workers/
COPY --from=vieneu-build /src/vieneu-worker/target/release/vs-worker-vieneu /opt/voice-studio/workers/
COPY --from=g2p-build /src/target/release/libsea_g2p_rs.so /opt/voice-studio/lib/
COPY --from=g2p-build /src/LICENSE /usr/share/doc/sea-g2p/
COPY services/engine/drivers /opt/voice-studio/drivers
COPY packages/adapter-sdk /opt/voice-studio/adapter-sdk
COPY LICENSE NOTICE /usr/share/doc/voice-studio/
COPY --chmod=755 packages/studio-engine/docker-entrypoint.sh /usr/local/bin/

# Everything written at runtime lives under /data, including the Python builds uv downloads:
# driver virtual environments point at them and must survive recreating the container.
ENV HOME=/data \
    HF_HOME=/data/huggingface \
    VOICE_STUDIO_DATA_DIR=/data/studio \
    VOICE_STUDIO_DRIVERS_DIR=/opt/voice-studio/drivers \
    VOICE_STUDIO_SDK_DIR=/opt/voice-studio/adapter-sdk \
    VOICE_STUDIO_NATIVE_WORKERS_DIR=/opt/voice-studio/workers \
    SEA_G2P_DYLIB_PATH=/opt/voice-studio/lib/libsea_g2p_rs.so \
    VOICE_STUDIO_SERVER_MODE=true \
    VOICE_STUDIO_PORT=6868

USER studio
WORKDIR /data
EXPOSE 6868
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --start-interval=2s \
    CMD ["curl", "-fsS", "-o", "/dev/null", "http://127.0.0.1:6868/health"]
ENTRYPOINT ["docker-entrypoint.sh"]
