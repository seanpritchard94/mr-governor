"""Every port of architecture section 6: its protocol, value types, a null or
stub implementation, and its :class:`~governor_core.registry.Port` with the
fail mode section 6 and principle 5 give it.

Only observability (``monitor``) and memory (``memory``) fail open, each with
a null object. Every other port fails closed and has no "off" mode: if its
adapter cannot start, the service does not start. Their stubs are ordinary
classes a composition root or a test registers explicitly; none is a null
object.

Build one :class:`~governor_core.registry.Registry` per port in the
composition root: ``Registry(MODEL_PORT)``. :data:`governor_core.ports.all.ALL_PORTS`
lists every port.

Import from the port's own module (``governor_core.ports.model``). This
package imports nothing, so the hook and engine-policy modules, which some
ports use, can import ports without a cycle.
"""
