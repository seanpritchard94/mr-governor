"""mr-governor CredentialIssuer adapter: an engine-local signing key, key rotation and the JWKS."""

from importlib.metadata import version

from governor_identity_local.issuer import ALGORITHM, LocalCredentialIssuer, TokenTooLongError
from governor_identity_local.keystore import KeyStore, KeyStoreError
from governor_identity_local.rotation import KeyRecord, RotationPlan, RotationPolicy

__version__ = version("governor-identity-local")

__all__ = [
    "ALGORITHM",
    "KeyRecord",
    "KeyStore",
    "KeyStoreError",
    "LocalCredentialIssuer",
    "RotationPlan",
    "RotationPolicy",
    "TokenTooLongError",
    "__version__",
]
