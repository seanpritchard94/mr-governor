# governor-identity-local

The engine's token issuer. It keeps an RSA signing key on the engine's own volume, signs the short-lived JWTs (phase tokens, engine tokens) that the gateway checks on every call, and publishes the public keys as a JWKS. It rotates keys on its own, with no background task.

## Where it fits

This is an adapter: it implements the `CredentialIssuer` port (`governor_core.ports.credentials`). It runs only in the **engine** container, which alone holds the signing key; no other container mounts the key volume.

- The engine's `VisitTokens` (`governor_core.engine.tokens`) decides which tokens to mint and when to renew them, and calls `mint`. The issuer signs what it is asked for and decides nothing.
- The engine serves `jwks()` at `GET /.well-known/jwks.json`. agentgateway's `jwtAuth` fetches it to verify every token, and memory-service verifies forwarded tokens against it too.
- The agent-worker never sees a key, only the tokens it is given (and renews through the engine's `POST /tokens/refresh`).

See [architecture section 7.1](../../docs/design/reference-architecture.md#71-identity-and-tool-access-at-the-mcp-gateway) and the [phase token](../../README.md#words-you-will-meet) entry in the glossary.

Tokens are RS256 JWTs (the algorithm spike S1 checked against agentgateway v1.8.1) with a `kid` header and these claims: `iss`, `aud`, `sub`, `run_id`, `role`, `deny` (a list, empty when nothing is denied), `models` (the model ids the bearer may call on the LLM listener, empty for none), `mem_scope` (only when set), `iat`, `nbf`, `exp` and `jti`.

## Using it

Entry point: group `governor.credential_issuer`, name `local` (`governor_identity_local.loader:load`).

| Option | Default | Meaning |
|---|---|---|
| `key_dir` | required | The engine's key volume. It must already exist. |
| `issuer` | required | The `iss` claim, which the gateway's `jwtAuth` expects. |
| `rotate_every_seconds` | 7 days | How long each key signs. |
| `publish_ahead_seconds` | 10 minutes | How long a new key is in the JWKS before it signs. Must be more than twice `JWKS_MAX_AGE_SECONDS` (60 s, the `max-age` the engine serves the JWKS with). |
| `max_token_ttl_seconds` | 13 hours | The longest token it mints (the engine token is the longest), and so how long a replaced key stays published. A longer request is refused (`TokenTooLongError`). |

The engine selects it with `GOVERNOR_CREDENTIAL_ISSUER` (the default is the core's `stub` issuer, whose tokens no gateway accepts). The compose stack sets:

```
GOVERNOR_CREDENTIAL_ISSUER='{"adapter": "local", "options": {"key_dir": "/keys", "issuer": "https://engine:8443"}}'
```

The engine's `GOVERNOR_TOKEN_TTL_SECONDS` (default 300) and `GOVERNOR_ENGINE_TOKEN_TTL_SECONDS` (default 12 hours) set token lifetimes; both must fit under `max_token_ttl_seconds`.

The port fails closed: a missing key directory, an unreadable key, a damaged record or a `publish_ahead_seconds` that is too short stops the engine at start.

### Keys and rotation

Each key is two files in `key_dir`: `<kid>.pem` (PKCS #8, mode 0600) and `<kid>.json` (its record: when it was created and when it signs from). Each is written to a temporary file, flushed and renamed into place, key first. On load, a leftover temporary file or a key with no record (a crash between the two writes) is removed, and a damaged record is refused.

Rotation runs on the engine's clock at every mint and every JWKS read (`rotation.plan_rotation`, a pure function):

- On a fresh volume the first key signs at once.
- `publish_ahead` before the signing key is due to be replaced, a new key is created and published, and it starts signing `publish_ahead` later. agentgateway caches the JWKS for its `max-age` and does not refetch on an unknown `kid` ([decision record 0001](../../docs/decisions/0001-spike-s1-agentgateway-mcp.md)), so every gateway has the new key before any token names it.
- A replaced key stays in the JWKS for `max_token_ttl` after the switch, until every token it signed has expired, and is then deleted.

The JWKS lists public keys only (`kty`, `n`, `e`, `kid`, `use: sig`, `alg: RS256`).

## Extension points

It implements `CredentialIssuer` (two methods: `mint(TokenRequest) -> IssuedToken` and `jwks()`) and passes `CredentialIssuerContract` from `governor_testkit.contracts.credentials`.

To keep the signing key somewhere else, such as a cloud KMS or an HSM, write a sibling adapter (for example `adapters/identity-<vendor>`) that signs the same claims with an algorithm the gateway's `jwtAuth` accepts, serves a JWKS that every gateway sees before a new key signs, passes the contract suite, and publishes a loader under `governor.credential_issuer`. Select it with `GOVERNOR_CREDENTIAL_ISSUER`. The engine needs no other change.

## Tests

```
uv run pytest adapters/identity-local
```

- `tests/contract/` runs `CredentialIssuerContract`.
- `tests/unit/` verifies tokens the way the gateway does (JWKS, `kid`, issuer, both audiences), the token-length limit, key persistence and file modes, the rotation timeline (publish ahead, switch, retire), a damaged volume, crash leftovers and the loader.

## Learn more

- [Decision record 0011](../../docs/decisions/0011-identity-and-token-refresh.md): identity and token refresh.
- [Decision record 0024](../../docs/decisions/0024-llm-listener.md): the `models` claim.
- [`services/engine`](../../services/engine/): the composition root that wires it and serves the JWKS.
