FROM scratch AS wheelhouse
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHON_DOTENV_DISABLED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
COPY requirements-web.txt .
RUN --mount=type=bind,from=wheelhouse,target=/wheels \
    if ls /wheels/*.whl >/dev/null 2>&1; then export PIP_NO_INDEX=1; fi && \
    pip install --disable-pip-version-check --no-cache-dir --timeout 90 --find-links=/wheels -r requirements-web.txt
COPY src src
COPY config config
COPY configs configs
COPY prompts prompts
COPY scripts/audit_phase04.py scripts/audit_phase04.py
RUN mkdir -p outputs/logs .cache data/live && chown -R 10001:10001 outputs .cache data/live
USER 10001
EXPOSE 8501
HEALTHCHECK --interval=20s --start-period=40s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/api/health',timeout=4)"
CMD ["python","-m","src.web.server","--host","0.0.0.0","--no-auto-sync"]
