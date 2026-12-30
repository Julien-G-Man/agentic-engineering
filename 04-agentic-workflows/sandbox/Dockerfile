FROM python:3.11-slim
RUN pip install --no-cache-dir pytest==8.4.2
COPY runner.py /opt/runner.py
USER 65534:65534
WORKDIR /work
ENTRYPOINT ["python", "-I", "/opt/runner.py"]
