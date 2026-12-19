FROM python:3.12-slim
LABEL org.opencontainers.image.source="https://github.com/hacimertgokhan/better-sound"
WORKDIR /app
COPY pyproject.toml LICENSE README.md ./
COPY better_sound ./better_sound
RUN pip install --no-cache-dir . && mkdir -p /audio && chown 10001 /audio
ENV BETTER_SOUND_DIR=/audio
USER 10001
WORKDIR /audio
ENTRYPOINT ["better-sound-mcp"]
