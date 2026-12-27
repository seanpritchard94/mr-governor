# governor-template-service

TODO: what this service does, and which architecture section it implements.

Build and check the image from the repository root (`make images` tags it `mr-governor/<directory>:dev`):

```sh
make images PROJECTS=<group>/<name>
scripts/check-image.sh "mr-governor/$(basename <group>/<name>):dev"
```

The image runs as a non-root user and its `HEALTHCHECK` expects `GET /healthz` to answer 200 on `$PORT`. The placeholder server in `src/governor_template_service/server.py` does only that: replace it with the service, and keep the health endpoint.
