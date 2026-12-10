from math import ceil
from time import perf_counter
import tracemalloc


def measure(cost, count, passes):
    elapsed = []
    result = None
    if not 1 <= passes <= 100:
        raise ValueError('passes must be in [1,100]')
    tracemalloc.start()
    try:
        for _ in range(passes):
            mark = perf_counter()
            result = cost()
            elapsed.append(perf_counter() - mark)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    p95 = sorted(elapsed)[ceil(0.95 * passes) - 1]
    return {
        'observations_per_second': count * passes / max(sum(elapsed), 1e-10),
        'p95_ms': p95 * 1000,
        'peak_bytes': peak,
        'observations': count,
        'passes': passes,
        'result': result,
    }
