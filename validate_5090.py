#!/usr/bin/env python3
"""Run inside a gradbridge checkout with CUDA frameworks installed. See docs/validation.md."""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def probe():
    # Same import order as conftest. Run in its own process to free GPU memory
    # and isolate driver/LLVM failures before pytest starts.
    import gradbridge.torch
    import torch
    import jax
    import tensorflow as tf
    import warp as wp

    print("Source", gradbridge.__file__)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible CUDA GPU in PyTorch. Check driver, wheel and CUDA_VISIBLE_DEVICES.")
    name = torch.cuda.get_device_name(0)
    print("PyTorch", name, "capability", torch.cuda.get_device_capability(), "CUDA", torch.version.cuda)
    if "5090" not in name or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("Select the RTX 5090 with CUDA_VISIBLE_DEVICES.")
    if (torch.ones(4, device="cuda") * 2).sum().item() != 8:
        raise RuntimeError("PyTorch CUDA computation failed")

    devices = jax.devices("gpu")
    print("JAX", devices)
    if len(devices) != 1 or float(jax.device_put(jax.numpy.ones(4), devices[0]).sum()) != 4:
        raise RuntimeError("JAX GPU computation failed. Check matching jaxlib, CUDA plugin and PJRT.")

    print("TensorFlow", tf.config.list_physical_devices("GPU"))
    with tf.device("/GPU:0"):
        total = tf.reduce_sum(tf.ones(4))
    if "GPU:0" not in total.device or float(total.numpy()) != 4:
        raise RuntimeError("TensorFlow computation did not run on GPU:0")

    wp.init()
    print("Warp", wp.get_cuda_device_count(), "CUDA devices")
    if wp.get_cuda_device_count() != 1 or wp.ones(4, dtype=wp.float32, device="cuda:0").numpy().sum() != 4:
        raise RuntimeError("Warp CUDA array check failed")
    print("GPU preflight passed")


def verify_report(path, expected_modules):
    cases = ET.parse(path).findall(".//testcase")
    skipped = [c for c in cases if c.find("skipped") is not None]
    failed = [c for c in cases if c.find("failure") is not None or c.find("error") is not None]
    modules = {part for c in cases for part in c.get("classname", "").split(".")}
    missing = sorted(expected_modules - modules)
    if not cases or skipped or failed or missing:
        raise RuntimeError(f"{len(cases)} cases, {len(skipped)} skipped, {len(failed)} failed, "
                           f"missing modules {missing}. See pytest.log and junit.xml.")
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Only check the GPU environment")
    parser.add_argument("--output", type=Path, default=Path("validation-results"), help="Parent directory for logs")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if not (root / "src/gradbridge").is_dir():
        root = Path.cwd()
    modules = {p.stem for p in (root / "tests").glob("test_*.py")}
    required = {"test_gpu", "test_gpu_advanced", "test_warp_capture", "test_rollout_reliability",
                "test_downstream", "test_reliability", "test_limitation_fixes",
                "test_matrix", "test_advanced", "test_torch_forward", "test_numerical_contracts"}
    if not (root / "src/gradbridge").is_dir() or required - modules:
        parser.error("Use the complete updated checkout. Missing tests: " + str(sorted(required - modules)))

    args.output.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="5090-", dir=args.output.resolve()))
    print("Results:", out, flush=True)
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", TF_FORCE_GPU_ALLOW_GROWTH="true",
               PYTHONPATH=str(root / "src"), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               PYTEST_ADDOPTS="", PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1")
    python = sys.executable
    status = {"status": "INCOMPLETE", "platform": platform.platform(), "python": sys.version,
              "executable": python, "visible_devices": env["CUDA_VISIBLE_DEVICES"]}

    def save():
        (out / "summary.json").write_text(json.dumps(status, indent=2) + "\n")

    def run(label, command, required=True):
        status["stage"] = label
        save()
        with (out / (label + ".log")).open("w", encoding="utf-8") as log:
            with subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, errors="replace") as proc:
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    if label != "packages":
                        print(line, end="", flush=True)
                code = proc.wait()
        if code and required:
            raise RuntimeError(f"{label} exited with code {code}. See {label}.log")

    try:
        if (root / ".git").exists() and shutil.which("git"):
            run("revision", ["git", "rev-parse", "HEAD"], required=False)
        if shutil.which("nvidia-smi"):
            run("driver", ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], required=False)
        run("packages", [python, "-c", "import importlib.metadata as m; "
             "print(*sorted(d.name+'=='+d.version for d in m.distributions()), sep='\\n')"])
        run("preflight", [python, str(Path(__file__).resolve()), "--internal-probe"])
        if args.check_only:
            status["status"] = "PREFLIGHT ONLY"
        else:
            report = out / "junit.xml"
            run("pytest", [python, "-m", "pytest", "tests", "-o", "addopts=", "-ra", "-q",
                           "-W", "error::gradbridge.HostCopyWarning", "-W", "error:gradbridge.from_warp(",
                           "--junitxml", str(report)])
            status["passed"] = verify_report(report, modules)
            run("spring", [python, "examples/spring_identification.py", "--device", "cuda"])
            status["status"] = "PASS"
    except (OSError, RuntimeError, ET.ParseError) as exc:
        status.update(status="FAIL", error=str(exc))
        print("Validation failed:", exc, file=sys.stderr)
        return 1
    finally:
        save()
        print(status["status"], out / "summary.json")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--internal-probe"]:
        probe()
    else:
        sys.exit(main())
