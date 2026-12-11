"""Opt-in, request-local wall-clock spans for the CPU benchmark."""
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter_ns


@dataclass
class Span:
    name: str
    parent: "Span | None"
    started_ns: int
    ended_ns: int = 0


_trace = ContextVar("facefind_trace", default=None)
_active = ContextVar("facefind_active_span", default=None)
_disabled = nullcontext()


@contextmanager
def capture():
    """Activate an independent span list. Enable only in local instrumentation."""
    records = []
    trace_token = _trace.set(records)
    active_token = _active.set(None)
    try:
        yield records
    finally:
        _active.reset(active_token)
        _trace.reset(trace_token)


@contextmanager
def _span(records, name):
    item = Span(name, _active.get(), perf_counter_ns())
    token = _active.set(item)
    try:
        yield
    finally:
        item.ended_ns = perf_counter_ns()
        records.append(item)
        _active.reset(token)


def span(name):
    records = _trace.get()
    return _disabled if records is None else _span(records, name)


def summarize(records, root="request"):
    """Aggregate completed spans relative to a named root.

    Subtract the union of immediate child intervals to avoid double-counting
    nested spans. Only include descendants of the selected root.
    """
    anchor, = (item for item in records if item.name == root)
    children = defaultdict(list)
    for item in records:
        children[id(item.parent)].append(item)
    totals = defaultdict(lambda: {"inclusive_ms": 0.0, "exclusive_ms": 0.0, "calls": 0})

    def visit(item):
        duration = item.ended_ns - item.started_ns
        covered = 0
        cursor = item.started_ns
        for child in sorted(children[id(item)], key=lambda value: value.started_ns):
            covered += max(0, child.ended_ns - max(cursor, child.started_ns))
            cursor = max(cursor, child.ended_ns)
            visit(child)
        row = totals[item.name]
        row["inclusive_ms"] += duration / 1e6
        row["exclusive_ms"] += (duration - covered) / 1e6
        row["calls"] += 1

    visit(anchor)
    return dict(totals)
