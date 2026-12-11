FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \\
    PYTHONUNBUFFERED=1 \\
    PORT=10000

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \\
    && pip install --no-cache-dir -r requirements.txt \\
    && groupadd --system app \\
    && useradd --system --gid app --create-home app \\
    && mkdir -p /app/uploads /app/app/static/audio \\
    && chown -R app:app /app

COPY --chown=app:app . .

USER app
EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \\
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','10000')+'/health', timeout=4)"

CMD ["gunicorn", "app:create_app()", "--config", "gunicorn.conf.py"]
