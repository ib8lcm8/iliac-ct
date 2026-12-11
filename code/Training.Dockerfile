FROM python:3.14.0-slim
WORKDIR iliac-study
COPY requirements.txt pyproject.toml protocol.toml ./
COPY code ./code
RUN python -m pip install --no-cache-dir -r requirements.txt .
ENTRYPOINT ["iliac-study"]
CMD ["--help"]
