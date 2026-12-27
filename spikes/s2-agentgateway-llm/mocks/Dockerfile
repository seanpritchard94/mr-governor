# One image for every mock in spike S2 (throwaway). The compose file picks the
# program with `command`.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY proto/ proto/
RUN python -m grpc_tools.protoc -I proto --python_out=. --grpc_python_out=. \
    proto/ext_mcp.proto proto/rls.proto proto/shared_envoy.proto
COPY *.py ./
RUN useradd --uid 10001 --no-create-home mock
USER 10001
EXPOSE 8000 9000
HEALTHCHECK --interval=2s --retries=15 CMD python -c "import os, socket; socket.create_connection(('127.0.0.1', int(os.environ.get('PORT', '8000'))), 1)"
