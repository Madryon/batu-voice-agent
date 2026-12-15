"""Thread-safe queue-backed EventBus (zero busy-wait loops)."""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

EventHandler = Callable[["Event"], None]
_STOP = object()


@dataclass(frozen=True)
class Event:
    """Immutable message published across Batu components."""
    topic: str
    payload: Any = None
    ts: float = field(default_factory=time.time)


class EventBus:
    """Asynchronous pub/sub bus backed by bounded queue.Queue."""

    def __init__(self, maxsize: int = 256, logger: logging.Logger | None = None) -> None:
        self._q: queue.Queue[Any] = queue.Queue(maxsize=max(8, int(maxsize)))
        self._subs: dict[str, list[EventHandler]] = {}
        self._lock = threading.RLock()
        self._log = logger or logging.getLogger(__name__)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def subscribe(self, topic: str, handler: EventHandler) -> None:
        """Register handler for an exact topic or '*' wildcard."""
        with self._lock:
            handlers = self._subs.setdefault(topic, [])
            if handler not in handlers:
                handlers.append(handler)

    def unsubscribe(self, topic: str, handler: EventHandler) -> None:
        """Remove a previously registered handler."""
        with self._lock:
            handlers = self._subs.get(topic)
            if handlers and handler in handlers:
                handlers.remove(handler)

    def _dispatch(self, event: Event) -> None:
        with self._lock:
            targets = list(self._subs.get(event.topic, ())) + list(self._subs.get("*", ()))
        for fn in targets:
            try:
                fn(event)
            except Exception:
                self._log.exception("Event handler error for topic '%s'", event.topic)

    def publish(self, topic: str, payload: Any = None) -> Event:
        """Enqueue event without blocking; drops oldest queued event if saturated."""
        evt = Event(topic=topic, payload=payload)
        if self._thread is None or not self._thread.is_alive():
            self._dispatch(evt)
            return evt
        try:
            self._q.put_nowait(evt)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(evt)
            except queue.Full:
                pass
        return evt

    def publish_sync(self, topic: str, payload: Any = None) -> Event:
        """Deliver an event synchronously (useful in deterministic tests and shutdown)."""
        evt = Event(topic=topic, payload=payload)
        self._dispatch(evt)
        return evt

    def start(self) -> None:
        """Start background dispatch worker using blocking Queue.get(timeout=...)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._worker, name="batu-eventbus", daemon=True)
            self._thread.start()

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is _STOP:
                break
            self._dispatch(item)

    def stop(self, timeout: float = 2.0) -> None:
        """Stop dispatcher thread cleanly."""
        self._stop.set()
        thread = self._thread
        if thread is None:
            return
        try:
            self._q.put_nowait(_STOP)
        except queue.Full:
            pass
        thread.join(timeout=timeout)
        self._thread = None
