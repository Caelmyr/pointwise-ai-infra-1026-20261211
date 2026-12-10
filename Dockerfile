FROM python:3.11-slim
WORKDIR /opt/echo
COPY src src
ENV PYTHONPATH=/opt/echo/src PYTHONDONTWRITEBYTECODE=1
EXPOSE 8080
CMD ["python3", "-m", "echopairs", "--journal", "/journal/relay.db", "serve", "--bind", "0.0.0.0", "--port", "8080"]
