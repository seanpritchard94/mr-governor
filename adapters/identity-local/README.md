# governor-identity-local

The `CredentialIssuer` port (architecture 7.1, plan 2.1) with an engine-local signing key. Entry point `governor.credential_issuer: local`.

Tokens are RS256 JWTs (the algorithm spike S1 verified against agentgateway v1.8.1) with a `kid` header and the claims of architecture 7.1: `iss`, `aud`, `sub`, `run_id`, `role`, `deny` (a list, empty when nothing is denied), `mem_scope` (when set), `iat`, `nbf`, `exp` and `jti`. The issuer signs what the engine asks for and decides nothing: which tokens to mint, and when to renew them, is the engine's `VisitTokens` (`governor_core.engine.tokens`).

## Options

| Option | Default | Meaning |
|--------|---------|---------|
| `key_dir` | required | The engine's key volume. It must exist; no other container mounts it. |
| `issuer` | required | The `iss` claim, which the gateway's `jwtAuth` expects. |
| `rotate_every_seconds` | 7 days | How long each key signs. |
| `publish_ahead_seconds` | 10 minutes | How long a new key is in the JWKS before it signs. Must be more than twice `JWKS_MAX_AGE_SECONDS` (60 s, the `max-age` the engine serves the JWKS with). |
| `max_token_ttl_seconds` | 13 hours | The longest token the issuer mints (the engine token is the longest), and so how long a replaced key stays published. A longer request is refused. |

## Keys and rotation

Each key is `<kid>.pem` (PKCS #8, mode 0600) and `<kid>.json` (its record: created, signs from) in `key_dir`, each written to a temporary file, flushed and renamed into place, key first. A load removes a leftover temporary file or a key with no record (a crash between the two writes) and refuses a damaged record, so the engine does not start with keys it cannot read (the port fails closed).

Rotation runs on the engine's clock at every mint and JWKS read, with no background task (`rotation.plan_rotation`, pure):

- On a fresh volume the first key signs at once.
- `publish_ahead` before the signing key is due to be replaced, a new key is created and published; it signs from `publish_ahead` later. agentgateway caches the JWKS for its `max-age` (at least 60 s) and does not refetch on an unknown `kid` (decision record 0001), so every gateway has the new key before any token names it.
- A replaced key stays in the JWKS for `max_token_ttl` after the switch, until every token it signed has expired, then it is deleted.

The JWKS lists public keys only (`kty`, `n`, `e`, `kid`, `use: sig`, `alg: RS256`).

## Tests

`tests/contract/` runs the `CredentialIssuer` contract suite. `tests/unit/` verifies tokens as the gateway does (JWKS, `kid`, issuer, both audiences), the token-length limit, key persistence and file modes, the rotation timeline (publish ahead, switch, retire), a damaged volume, crash leftovers and the loader.
