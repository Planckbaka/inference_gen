#!/usr/bin/env python3
"""Simulate static batching versus continuous batching."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Request:
    req_id: int
    arrival: int
    remaining: int
    start: int | None = None
    finish: int | None = None


def make_requests() -> list[Request]:
    # Mix short and long generations. Arrival times are decode steps.
    spec = [
        (0, 0, 4),
        (1, 0, 12),
        (2, 1, 3),
        (3, 2, 10),
        (4, 3, 2),
        (5, 6, 8),
        (6, 7, 5),
        (7, 8, 3),
    ]
    return [Request(req_id, arrival, length) for req_id, arrival, length in spec]


def summarize(name: str, requests: list[Request], now: int, slots: int) -> None:
    waits = [req.start - req.arrival for req in requests if req.start is not None]
    turns = [req.finish - req.arrival for req in requests if req.finish is not None]
    print(f"\n{name}")
    print(f"slots={slots} finished_at_step={now}")
    print(f"avg queue wait: {sum(waits) / len(waits):.2f} steps")
    print(f"avg turnaround: {sum(turns) / len(turns):.2f} steps")


def run_static(slots: int) -> None:
    pending = make_requests()
    finished: list[Request] = []
    now = 0
    while pending:
        ready = [req for req in pending if req.arrival <= now]
        if len(ready) < slots and any(req.arrival > now for req in pending):
            now += 1
            continue
        batch = ready[:slots]
        if not batch:
            now += 1
            continue
        for req in batch:
            req.start = now
        longest = max(req.remaining for req in batch)
        now += longest
        for req in batch:
            req.remaining = 0
            req.finish = now
            pending.remove(req)
            finished.append(req)
    summarize("static batching", finished, now, slots)


def run_continuous(slots: int) -> None:
    pending = make_requests()
    running: list[Request] = []
    finished: list[Request] = []
    now = 0
    while pending or running:
        while len(running) < slots:
            ready = [req for req in pending if req.arrival <= now]
            if not ready:
                break
            req = ready[0]
            req.start = now
            pending.remove(req)
            running.append(req)
        if not running:
            now += 1
            continue
        now += 1
        still_running = []
        for req in running:
            req.remaining -= 1
            if req.remaining == 0:
                req.finish = now
                finished.append(req)
            else:
                still_running.append(req)
        running = still_running
    summarize("continuous batching", finished, now, slots)


def main() -> None:
    slots = 2
    print("Each step, every running request generates one token.")
    print("Static batching waits for the longest request in the batch.")
    print("Continuous batching frees a slot as soon as a request finishes.")
    run_static(slots)
    run_continuous(slots)


if __name__ == "__main__":
    main()
