# SPDX-License-Identifier: Apache-2.0

"""Non-blocking tick log and the 30-second fault ring."""

from __future__ import annotations

import queue
import threading
from pathlib import Path


class FaultRing:
    def __init__(self, capacity: int, record_size: int) -> None:
        self._slots = [bytearray(record_size) for _ in range(capacity)]
        self._lengths = [0] * capacity
        self._index = 0
        self._count = 0
        self.capacity = capacity

    def push(self, record: bytes) -> None:
        slot = self._slots[self._index]
        length = min(len(record), len(slot))
        slot[:length] = record[:length]
        self._lengths[self._index] = length
        self._index = (self._index + 1) % self.capacity
        self._count = min(self.capacity, self._count + 1)

    def snapshot(self) -> list[bytes]:
        if self._count == 0:
            return []
        start = (self._index - self._count) % self.capacity
        records: list[bytes] = []
        for offset in range(self._count):
            index = (start + offset) % self.capacity
            records.append(bytes(self._slots[index][: self._lengths[index]]))
        return records


class TickLogger:
    def __init__(self, path: Path | None, record_size: int) -> None:
        self.path = path
        self.dropped = 0
        self.ring = FaultRing(capacity=1500, record_size=record_size)
        self._queue: queue.Queue[tuple[int, bytes] | None] = queue.Queue(maxsize=64)
        self._thread: threading.Thread | None = None
        self._file = None
        self._writer = None
        self._channel = 0
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("wb")
            from mcap.writer import Writer

            self._writer = Writer(self._file)
            self._writer.start(profile="macrodog", library="macrodog-runtime")
            schema_id = self._writer.register_schema(
                name="macrodog.Tick",
                encoding="raw",
                data=b"macrodog tick record v1",
            )
            self._channel = self._writer.register_channel(
                topic="/control/tick",
                message_encoding="raw",
                schema_id=schema_id,
            )
            self._thread = threading.Thread(target=self._drain, name="macrodog-log", daemon=True)
            self._thread.start()

    def push(self, record: bytes, time_ns: int) -> None:
        self.ring.push(record)
        if self._writer is None:
            return
        try:
            self._queue.put_nowait((time_ns, record))
        except queue.Full:
            self.dropped += 1

    def close(self) -> None:
        if self._thread is not None:
            self._queue.put(None)
            self._thread.join(timeout=2.0)
        if self._writer is not None and self._file is not None:
            self._writer.finish()
            self._file.close()
            self._writer = None
            self._file = None

    def _drain(self) -> None:
        assert self._writer is not None
        while True:
            item = self._queue.get()
            if item is None:
                return
            time_ns, record = item
            self._writer.add_message(self._channel, time_ns, record, time_ns)
