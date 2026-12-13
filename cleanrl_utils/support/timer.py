import time
import torch
from collections import defaultdict
from contextlib import contextmanager

# timer for debugging bottlenecks
class Timer:
    def __init__(self, device):
        self.device = device
        self.seconds = defaultdict(float)
        self.peak_memory_mib = defaultdict(float)

    @contextmanager
    def __call__(self, name):
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        yield
        if cuda:
            torch.cuda.synchronize()
            self.peak_memory_mib[name] = max(self.peak_memory_mib[name], torch.cuda.max_memory_allocated() / 2**20)
        self.seconds[name] += time.perf_counter() - start

    def report(self, writer, global_step):
        total = sum(self.seconds.values()) or 1.0
        for name, seconds in self.seconds.items():
            writer.add_scalar(f"time/{name}_seconds", seconds, global_step)
            writer.add_scalar(f"time/{name}_fraction", seconds / total, global_step)
        for name, mib in self.peak_memory_mib.items():
            writer.add_scalar(f"memory/{name}_peak_mib", mib, global_step)
        self.seconds.clear(); self.peak_memory_mib.clear()