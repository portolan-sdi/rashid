"""The ``User-Agent`` every outgoing request sends, in one stdlib-only module all passes import.

Raster reads go through GDAL's own HTTP stack and send ``GDAL/x.y.z``, not this agent.
"""

from __future__ import annotations

from functools import lru_cache

_PROJECT_URL = "https://github.com/portolan-sdi/rashid"


@lru_cache(maxsize=1)
def user_agent() -> str:
    """The ``User-Agent`` every request this package sends must carry, read at first use.

    Cloudflare answers the urllib default agent with a 403 page that a pass reads as the asset.
    """
    from rashid_core import _package

    return f"rashid/{_package.version()} (+{_PROJECT_URL})"
