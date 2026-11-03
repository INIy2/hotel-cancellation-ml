# syntax=docker/dockerfile:1
#
# Образ для запуска ML-пайплайна и скоринга.
#   docker build -t hotel-cancellation-ml .
#   docker run --rm hotel-cancellation-ml pipeline            # весь сценарий
#   docker compose run --rm pipeline                          # то же, результаты на хосте
#
# Многоэтапная сборка: в итоговый образ попадает только готовое окружение,
# без Poetry, компиляторов и кэшей.

# ---------------------------------------------------------------- builder --
FROM python:3.12-slim AS builder

ENV POETRY_VERSION=2.5.1 \
    POETRY_NO_INTERACTION=1 \
    POETRY_VIRTUALENVS_IN_PROJECT=1 \
    POETRY_VIRTUALENVS_CREATE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN pip install "poetry==${POETRY_VERSION}"

WORKDIR /app

# 1) Сначала только описание зависимостей: этот слой кэшируется и пересобирается,
#    лишь когда меняются pyproject.toml / poetry.lock.
COPY pyproject.toml poetry.lock poetry.toml README.md ./
RUN poetry install --only main --no-root

# 2) Затем исходный код и установка самого пакета (команда hotel-ml).
COPY src ./src
RUN poetry install --only main

# ---------------------------------------------------------------- runtime --
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="hotel-cancellation-ml" \
      org.opencontainers.image.description="Прогноз отмены гостиничных бронирований"

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

# Непривилегированный пользователь - контейнер не работает от root.
RUN useradd --create-home --uid 1000 app

WORKDIR /app
COPY --from=builder /app/.venv ./.venv
COPY src ./src
COPY configs ./configs
RUN mkdir -p data models reports && chown -R app:app /app

USER app

# Данные, реестр моделей и отчёты - снаружи контейнера (см. docker-compose.yml).
VOLUME ["/app/data", "/app/models", "/app/reports"]

# Порт HTTP-сервиса (команда serve)
EXPOSE 8000

ENTRYPOINT ["hotel-ml"]
CMD ["--help"]
