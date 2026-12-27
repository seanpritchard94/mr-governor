"""How a port or subscriber behaves when its implementation fails."""

from enum import StrEnum


class FailMode(StrEnum):
    """What happens when a known implementation fails (architecture principle 5).

    ``OPEN``: degrade to the null object (observability, memory). ``CLOSED``:
    stop (authorization, guards). There is no "off" mode for a closed port.
    """

    OPEN = "open"
    CLOSED = "closed"
