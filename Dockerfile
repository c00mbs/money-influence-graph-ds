FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY config.example.json ./

RUN pip install --no-cache-dir . && useradd --create-home appuser
USER appuser

# Default: run the labelled evaluation. Override with e.g.
#   docker run money-influence-graph-ds money-influence-graph ask "Who funded Maya Alvarez?"
CMD ["money-influence-graph", "eval"]
