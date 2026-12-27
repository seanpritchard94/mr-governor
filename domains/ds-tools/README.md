# governor-ds-tools

TODO: what this service does, and which architecture section it implements.

Build and check the image from the repository root (`make images` tags it `mr-governor/<directory>:dev`):

```sh
make images PROJECTS=domains/ds-tools
scripts/check-image.sh "mr-governor/$(basename domains/ds-tools):dev"
```

The image runs as a non-root user and its `HEALTHCHECK` expects `GET /healthz` to answer 200 on `$PORT`. The placeholder server in `src/governor_ds_tools/server.py` does only that: replace it with the service, and keep the health endpoint.
