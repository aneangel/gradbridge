"""Report first invocation and warmed wall times with explicit completion."""

from time import perf_counter_ns

import numpy as np


def measure(label, run, wait, repeats=20):
    times = []
    for i in range(repeats + 4):
        start = perf_counter_ns()
        result = run()
        submitted = perf_counter_ns()
        wait(result)
        done = perf_counter_ns()
        if i == 0:
            first = (done - start) / 1e6
        if i >= 4:
            times.append(((submitted - start) / 1e3, (done - submitted) / 1e3, (done - start) / 1e3))
    print(
        label,
        "first_ms",
        round(first, 4),
        "warm_median_us submit/wait/total",
        np.round(np.median(times, axis=0), 3),
        flush=True,
    )
    return result
