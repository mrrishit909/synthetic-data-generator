FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.13-slim AS base
WORKDIR /app
# CPU-only PyTorch: the default Linux wheel bundles CUDA and is several GB larger
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY synth/ synth/
RUN pip install --no-cache-dir -e . && python -m spacy download en_core_web_sm

FROM base AS test
RUN pip install --no-cache-dir -e ".[dev]"
COPY tests/ tests/
CMD ["pytest"]

FROM base
COPY --from=web /web/dist web/dist
CMD ["uvicorn", "synth.api:app", "--host", "0.0.0.0", "--port", "8000"]
