"""Operating settings and cancellation-safe CPU execution for serialized requests."""
import asyncio
from dataclasses import dataclass
import os


@dataclass(frozen=True)
class RuntimeSettings:
    execution: str = "inline"
    request_events: bool = False

    def __post_init__(self):
        if self.execution not in ("inline", "worker"):
            raise ValueError("FACEFIND_CPU_EXECUTION must be inline or worker.")
        if type(self.request_events) is not bool:
            raise ValueError("Request event logging requires a boolean.")

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        events = env.get("FACEFIND_REQUEST_EVENTS", "0")
        if events not in ("0", "1"):
            raise ValueError("FACEFIND_REQUEST_EVENTS must be 0 or 1.")
        return cls(env.get("FACEFIND_CPU_EXECUTION", "inline"), events == "1")


DEFAULT_RUNTIME = RuntimeSettings()


async def run_cpu(request, operation, *args):
    """The API POST lock bounds work to one operation, including on cancellation."""
    settings = getattr(request.app.state, "runtime_settings", DEFAULT_RUNTIME)
    if settings.execution == "inline":
        return operation(*args)
    worker = asyncio.create_task(asyncio.to_thread(operation, *args))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        # The caller still owns the POST lock and any upload used by native code.
        # Drain the operation before allowing cleanup or the next engine operation.
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not worker.cancelled():
            worker.exception()
        raise
