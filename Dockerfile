FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/* && useradd -m odf
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app
COPY checkpoints ./checkpoints
RUN pip install --no-cache-dir .[api,dashboard]
USER odf
EXPOSE 8000 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health')"
CMD ["opendeepfake", "serve", "--host", "0.0.0.0", "--port", "8000"]
