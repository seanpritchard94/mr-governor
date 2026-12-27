# governor-template-service

TODO: what this service does, and which architecture section it implements.

Build the image from the repository root:

```sh
docker build -f <group>/<name>/Dockerfile -t governor-template-service .
scripts/check-image.sh governor-template-service
```

The image runs as a non-root user and its `HEALTHCHECK` expects `GET /healthz` to answer 200 on `$PORT`. The placeholder server in `src/governor_template_service/server.py` does only that: replace it with the service, and keep the health endpoint.
