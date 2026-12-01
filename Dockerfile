FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/huggingface \
    PIP_NO_CACHE_DIR=1

WORKDIR /opt/muster
COPY . /opt/muster
RUN python -m pip install --upgrade pip && \
    python -m pip install ".[inference]"

VOLUME ["/inputs", "/outputs", "/opt/huggingface"]
ENTRYPOINT ["muster-infer"]
