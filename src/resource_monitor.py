"""Process and GPU memory monitoring for training workloads.

:class:`PeakMemoryMonitor` samples RSS memory in a background thread and,
when CUDA is available, includes peak allocated GPU memory. It reports the
combined peak increase observed during a training step and can be used as a
context manager or called explicitly via :meth:`~PeakMemoryMonitor.start` and
:meth:`~PeakMemoryMonitor.stop`.

Example::

    with PeakMemoryMonitor() as monitor:
        train(...)
    print(f"Peak memory delta: {monitor.stop():.1f} MB")
"""

from __future__ import annotations

import os
import threading
from types import TracebackType

import psutil

try:
    import torch
except ImportError:  # pragma: no cover - torch is an application dependency
    torch = None


def get_process_memory_mb() -> float:
    """Return the current process RSS (resident set size) in megabytes.

    Returns:
        Memory usage of the current process in MB.
    """
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


class PeakMemoryMonitor:
    """Sample process RSS and CUDA allocations during an operation.

    The monitor runs a lightweight polling thread at *interval_seconds*
    and records the maximum memory usage seen. The result combines the peak
    process-RSS increase with the peak CUDA-allocation increase. Measuring
    increases isolates one operation from memory already held by the server.

    Args:
        interval_seconds: How often (in seconds) to poll memory usage.
            Smaller values are more accurate but consume more CPU.
    """

    def __init__(self, interval_seconds: float = 0.05) -> None:
        self.interval_seconds = interval_seconds
        self.start_mb: float = 0.0
        self.peak_mb: float = 0.0
        self._result_mb: float = 0.0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._running: bool = False
        self._cuda_start_bytes: list[int] = []

    def start(self) -> PeakMemoryMonitor:
        """Begin memory sampling.

        Returns:
            *self*, so the monitor can be used as a context manager.
        """
        if self._running:
            return self

        self.start_mb = get_process_memory_mb()
        self.peak_mb = self.start_mb
        self._result_mb = 0.0
        self._stop_event.clear()
        self._running = True
        self._cuda_start_bytes = []
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
            for device_index in range(torch.cuda.device_count()):
                self._cuda_start_bytes.append(torch.cuda.memory_allocated(device_index))
                torch.cuda.reset_peak_memory_stats(device_index)
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def _sample(self) -> None:
        """Polling loop executed by the background thread."""
        while not self._stop_event.wait(self.interval_seconds):
            self.peak_mb = max(self.peak_mb, get_process_memory_mb())

    def stop(self) -> float:
        """Stop sampling and return the combined peak memory delta in MB.

        Returns:
            Peak CPU RSS increase plus peak CUDA allocation increase,
            clamped to zero and rounded to two decimal places. Returns the
            cached result if called more than once.
        """
        if not self._running:
            return self._result_mb

        self.peak_mb = max(self.peak_mb, get_process_memory_mb())
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

        cpu_delta_mb = max(0.0, self.peak_mb - self.start_mb)
        gpu_delta_mb = 0.0
        if self._cuda_start_bytes and torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
            gpu_delta_bytes = sum(
                max(0, torch.cuda.max_memory_allocated(device_index) - start_bytes)
                for device_index, start_bytes in enumerate(self._cuda_start_bytes)
            )
            gpu_delta_mb = gpu_delta_bytes / (1024 * 1024)

        self._result_mb = round(cpu_delta_mb + gpu_delta_mb, 2)
        self._running = False
        return self._result_mb

    def __enter__(self) -> PeakMemoryMonitor:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()
