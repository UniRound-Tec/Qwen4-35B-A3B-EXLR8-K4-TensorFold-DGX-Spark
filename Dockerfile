ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
FROM ${BASE_IMAGE}

ARG INSTALL_DEPS=0

# Copy recipe source & runtime scripts in a single layer to stay compact even over deep base images.
COPY config /opt/recipe/config
COPY runtime /opt/recipe/runtime
COPY scripts /opt/recipe/scripts
COPY vendor /opt/recipe/vendor
COPY requirements-runtime.txt /opt/recipe/requirements-runtime.txt

RUN if [ "$INSTALL_DEPS" = "1" ]; then \
      python3 -m pip install --no-cache-dir -r /opt/recipe/requirements-runtime.txt; \
    fi \
 && python3 /opt/recipe/scripts/check_runtime.py --src /opt/recipe/vendor

ENV PYTHONPATH=/opt/recipe/vendor \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    TENSORFOLD_NO_UPDATE_CHECK=1 \
    TENSORFOLD_ENGINE=python \
    TENSORFOLD_MEMORY_RESERVE_GIB=8 \
    TENSORFOLD_VISION_WORKSPACE_MIB=2048 \
    TENSORFOLD_PREFILL_ROWS=4096 \
    TENSORFOLD_KEEP_PREFIXES=64 \
    TF_QWEN_DEFAULTS_FILE=/opt/recipe/config/defaults.json \
    TF_QWEN4_PREFILL_HC_FUSE=1 \
    TF_QWEN_DRAFT_BULK_TAPS=0

LABEL org.opencontainers.image.title="Qwen4-35B-A3B-EXLR8-K4-TensorFold-DGX-Spark" \
      org.opencontainers.image.licenses="Apache-2.0 AND MIT" \
      recipe.snapshot="2026-12-06" \
      recipe.weights="not-included"

ENTRYPOINT ["python3", "/opt/recipe/runtime/serve.py"]
