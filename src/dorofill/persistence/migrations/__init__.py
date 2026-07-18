"""Schema migration definitions (static SQL only)."""

from __future__ import annotations

from dorofill.persistence.migrations.builtin_v1 import (
    BUILTIN_SCHEMA_VERSION,
    BUILTIN_V1_SQL,
)
from dorofill.persistence.migrations.cache_v1 import (
    CACHE_SCHEMA_VERSION,
    CACHE_V1_SQL,
)
from dorofill.persistence.migrations.user_v1 import USER_SCHEMA_VERSION, USER_V1_SQL

__all__ = [
    "BUILTIN_SCHEMA_VERSION",
    "BUILTIN_V1_SQL",
    "CACHE_SCHEMA_VERSION",
    "CACHE_V1_SQL",
    "USER_SCHEMA_VERSION",
    "USER_V1_SQL",
]
