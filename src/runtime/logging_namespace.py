"""The logger namespace TREX shares with a host program."""

import logging
from typing import Optional


#: The namespace an embedded TREX shares with its host; standalone TREX keeps ``trex``.
_host_namespace: str = "trex"


def get_logger(name: str, *, namespace: str = "trex") -> logging.Logger:
    """Return a logger under the supplied host namespace without side effects."""
    normalized = str(name)
    if normalized == namespace or normalized.startswith(namespace + "."):
        return logging.getLogger(normalized)
    return logging.getLogger(namespace + "." + normalized.lstrip("."))


def host_logger(name: str) -> logging.Logger:
    """The logger for ``name`` under the host namespace set by the embedding package."""
    return get_logger(name, namespace=_host_namespace)


def set_host_namespace(namespace: Optional[str]) -> None:
    """Name the package an embedded TREX shares; an empty value restores standalone ``trex``."""
    global _host_namespace
    _host_namespace = str(namespace) if namespace else "trex"
