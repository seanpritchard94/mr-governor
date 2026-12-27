# Stub MCP target for spike S1 (throwaway). One image plays every target.
FROM python:3.12-slim
RUN useradd --create-home --uid 10001 stub
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY stub_mcp.py .
USER stub
EXPOSE 8000
HEALTHCHECK --interval=2s --timeout=2s --retries=15 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["python", "stub_mcp.py"]
