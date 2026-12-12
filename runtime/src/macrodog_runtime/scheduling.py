# SPDX-License-Identifier: Apache-2.0

"""Best-effort real-time setup and the systemd watchdog ping."""

from __future__ import annotations

import gc
import os
import socket


def sd_notify(message: str) -> None:
    address = os.environ.get("NOTIFY_SOCKET")
    if not address:
        return
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        if address.startswith("@"):
            address = "\0" + address[1:]
        sock.sendto(message.encode(), address)
    except OSError:
        return
    finally:
        sock.close()


def prepare_control_thread(core: int | None) -> str:
    """Pin, lock, and freeze the allocator. Failures are reported, not fatal."""

    notes: list[str] = []
    if core is not None:
        try:
            os.sched_setaffinity(0, {core})
            notes.append(f"affinity={core}")
        except (AttributeError, OSError) as exc:
            notes.append(f"affinity skipped: {exc}")
    try:
        param = os.sched_param(20)  # type: ignore[attr-defined]
        os.sched_setscheduler(0, os.SCHED_FIFO, param)  # type: ignore[attr-defined]
        notes.append("fifo")
    except (AttributeError, OSError) as exc:
        notes.append(f"fifo skipped: {exc}")
    gc.collect()
    gc.freeze()
    notes.append("gc frozen")
    return "; ".join(notes)
