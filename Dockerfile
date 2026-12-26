FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt/training
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install . --no-deps \
    && python -m pip check \
    && useradd --create-home --uid 10001 trainer \
    && mkdir /work && chown trainer:trainer /work
COPY scripts/smoke.py /opt/training/smoke.py
COPY benchmarks /opt/training/benchmarks
USER trainer
WORKDIR /work
CMD ["llm-train", "--steps", "10", "--output", "results/baseline.json"]
