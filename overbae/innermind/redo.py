"""A dispatcher's request to run again.

A tick that finds another one admitting cannot admit anything, and the one admitting may have
read its rows just before this tick's cause committed. So every tick asks for a repeat before it
tries the lock, and the holder clears the ask right after it takes the lock: whatever committed
before that is seen by the holder's own reads, and anything asked after it makes the holder run
again once it has committed.
"""

from __future__ import annotations

import logging

from django.core.cache import cache

logger = logging.getLogger(__name__)

TTL_SECONDS = 120


class Redo:
    def __init__(self, key: str):
        self.key = key

    def ask(self) -> None:
        try:
            cache.set(self.key, "1", TTL_SECONDS)
        except Exception:  # noqa: BLE001 — the beat resumes the dispatcher if the cache is down
            logger.warning("%s flag not set", self.key, exc_info=True)

    def clear(self) -> None:
        try:
            cache.delete(self.key)
        except Exception:  # noqa: BLE001
            logger.warning("%s flag not cleared", self.key, exc_info=True)

    def pending(self) -> bool:
        try:
            return bool(cache.get(self.key))
        except Exception:  # noqa: BLE001
            logger.warning("%s flag unreadable", self.key, exc_info=True)
            return False
