"""Case 2: a cache for FieldSat's read-only tools (list_fields, get_weather_context, get_satellite_analysis).

The same lookup used to run again and again: every question about a field fetched its weather and satellite
data from FieldSat, even seconds after the last one. `cached_tools` wraps each FieldSat tool once, at startup,
so every agent shares one `ToolCache`.

Design rules, each pinned by a test in tests/test_tool_cache.py:
- Key: the tool's name and the arguments the tool **actually receives**, as canonical JSON. The cache wraps the
  tool itself, not a middleware: FieldSatReport rewrites `field_id` inside the middleware chain, so a middleware
  cache could see the field the model wrote instead of the field that is used, and mix two fields up.
- Lifetime: TOOL_CACHE_TTL_S, measured on a monotonic clock. 0 turns the cache off.
- Failures are never cached: a call that raises stores nothing, so the next call tries FieldSat again.
- Every caller gets its own deep copy: ToolOutputFence edits a reply in place, and a shared object would let one
  farmer's fence change what the next farmer receives (and hide the next injection from the trace).
- Concurrent identical misses share one call (single-flight, a lock per key): ten farmers asking about one field
  at the same moment cause one FieldSat call.
- At most `max_entries` entries; the least recently used is evicted first.
- It lives in this process: lost on restart, not shared between replicas (Redis would do both).
"""

import asyncio
import copy
import json
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

from langchain.tools import BaseTool

from agrivibe.core.mcp import FieldSat

logger = logging.getLogger(__name__)

DEFAULT_MAX_ENTRIES = 256  # fields x 3 tools; far more than a cooperative's fields

Key = tuple[str, str]


def cache_key(tool_name: str, arguments: dict[str, Any]) -> Key:
    """The tool's name and its arguments as canonical JSON, so {"a": 1, "b": 2} and {"b": 2, "a": 1} match."""
    return tool_name, json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)


class ToolCache:
    """Results of read-only tool calls, reused for `ttl_s` seconds."""

    def __init__(
        self,
        ttl_s: float,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        clock: Callable[[], float] = time.monotonic,
    ):
        """Initializes an empty cache.

        Args:
            ttl_s: How long a result is reused, in seconds (TOOL_CACHE_TTL_S). 0 or less turns caching off.
            max_entries: The most results kept. Past it, the least recently used one is evicted.
            clock: Returns the time in seconds. Tests pass a fake one; it must never go backwards.
        """
        self.ttl_s, self.max_entries, self._clock = ttl_s, max_entries, clock
        self._entries: OrderedDict[Key, tuple[float, Any]] = OrderedDict()  # key -> (expires_at, value)
        self._locks: dict[Key, asyncio.Lock] = {}
        self.hits = self.misses = 0

    @property
    def enabled(self) -> bool:
        return self.ttl_s > 0

    def __len__(self) -> int:
        return len(self._entries)

    def _fresh(self, key: Key) -> tuple[bool, Any]:
        """(True, a copy of the value) when the key holds an unexpired result, else (False, None)."""
        entry = self._entries.get(key)
        if entry is None:
            return False, None
        expires_at, value = entry
        if self._clock() >= expires_at:
            del self._entries[key]
            return False, None
        self._entries.move_to_end(key)  # most recently used
        return True, copy.deepcopy(value)

    def _store(self, key: Key, value: Any) -> None:
        self._entries[key] = (self._clock() + self.ttl_s, copy.deepcopy(value))
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            evicted, _ = self._entries.popitem(last=False)
            lock = self._locks.get(evicted)
            if lock is not None and not lock.locked():
                del self._locks[evicted]

    async def get_or_call(self, key: Key, call: Callable[[], Awaitable[Any]]) -> Any:
        """Returns the cached result for `key`, or awaits `call()`, caches what it returns and returns it.

        If `call()` raises, nothing is cached and the exception propagates. If the caller is cancelled (a
        specialist's time limit), the lock is released and the next waiter makes the call itself.
        """
        if not self.enabled:
            return await call()
        found, value = self._fresh(key)
        if found:
            self.hits += 1
            return value
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            found, value = self._fresh(key)  # another caller may have filled it while we waited
            if found:
                self.hits += 1
                return value
            self.misses += 1
            value = await call()  # raises: nothing stored
            self._store(key, value)
            return copy.deepcopy(value)

    def clear(self) -> None:
        self._entries.clear()


def cached_tool(tool: BaseTool, cache: ToolCache) -> BaseTool:
    """A copy of an async tool whose calls go through `cache`. The name, description and schema are unchanged."""
    original = tool.coroutine
    if original is None:
        raise TypeError(f"{tool.name} has no coroutine; only async (MCP) tools can be cached")

    async def call_cached(**arguments: Any) -> Any:
        return await cache.get_or_call(cache_key(tool.name, arguments), lambda: original(**arguments))

    return tool.model_copy(update={"coroutine": call_cached})


def cached_tools(tools: list[BaseTool], cache: ToolCache) -> list[BaseTool]:
    """Every tool wrapped by `cache`, in the same order. With the cache off, the tools are returned unchanged."""
    if not cache.enabled:
        return list(tools)
    logger.info("Tool cache on: %s, %gs", ", ".join(t.name for t in tools), cache.ttl_s)
    return [cached_tool(tool, cache) for tool in tools]


def with_tool_cache(fieldsat: FieldSat, cache: ToolCache) -> FieldSat:
    """The same FieldSat (tools and instructions) with every tool going through `cache`.

    All three FieldSat tools are read-only lookups, which is what makes them safe to cache.
    """
    return replace(fieldsat, tools=cached_tools(fieldsat.tools, cache))
