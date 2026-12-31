"""Trace warmed trajectory submission with NVTX. Wait outside the marked ranges."""

import torch
import jax
import numpy as np

from benchmarks.bench_resident import build, inputs


def main():
    jax.config.update("jax_enable_x64", True)
    assert jax.default_backend() == "gpu"
    with torch.cuda.stream(torch.cuda.Stream()):
        for family in ("standard", "mixed"):
            arrays = inputs(128, 64, 12, 1091)
            if family == "mixed":
                arrays[0][::2] = arrays[0][::2, ::-1].copy()
            for fw in ("torch", "jax"):
                args = tuple(
                    torch.tensor(t, device="cuda") if fw == "torch" else jax.device_put(t) for t in arrays
                )
                for mode in ("resident", "checked"):
                    invoke = build(fw, mode, args, True)
                    for i in range(2):
                        torch.cuda.nvtx.range_push(f"resident_{family}_{fw}_{mode}_{i}")
                        result = invoke()
                        torch.cuda.nvtx.range_pop()
                        if fw == "torch":
                            torch.cuda.current_stream().synchronize()
                        else:
                            jax.block_until_ready(result)
                    if mode == "checked":
                        result, info = result
                        status = np.asarray(info.status.cpu() if fw == "torch" else info.status)
                        np.testing.assert_array_equal(status[::2], 0 if family == "mixed" else 1)
                        np.testing.assert_array_equal(status[1::2], 1)
                        assert np.asarray(info.finite.cpu() if fw == "torch" else info.finite).all()
                    assert np.isfinite(np.asarray(result[0].cpu() if fw == "torch" else result[0])).all()


if __name__ == "__main__":
    main()
