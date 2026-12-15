"""Sample GPU usage and Python RSS for one fit on a single NVIDIA device."""


def fit_with_peak(model, *args, **kwargs):
    import datetime as dt
    import inspect
    import json
    import os
    import subprocess
    import threading
    import time
    from importlib import metadata
    from pathlib import Path
    import jax
    import psutil

    devices = jax.local_devices()
    if len(devices) != 1 or devices[0].platform not in ("gpu", "cuda"):
        raise RuntimeError("Select a single NVIDIA GPU for profiling.")
    device = devices[0]
    proc = psutil.Process(os.getpid())
    def smi(fields):
        lines = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
            text=True, timeout=5
        ).strip().splitlines()
        if len(lines) != 1:
            raise RuntimeError("nvidia-smi must report exactly one GPU.")
        return [s.strip() for s in lines[0].split(",")]

    def jax_memory():
        try:
            stats = device.memory_stats() or {}
            return {k: round(int(stats[k]) / 2**30, 4) for k in
                    ("bytes_in_use", "peak_bytes_in_use", "bytes_reserved", "peak_bytes_reserved")
                    if stats.get(k) is not None}
        except Exception:
            return {}

    name, total, driver = smi("name,memory.total,driver_version")
    report = {"gpu":name, "device_total_MiB":int(total), "driver":driver,
              "jax_device":str(device), "process_pid":proc.pid,
              "sampling_interval_target_s":0.5, "scope":"one model.fit call, including any JIT and synchronization",
              "note":"GPU used is for the entire device, including preallocation. RSS is for the Python process. JAX peaks span the allocator lifetime."}
    report["versions"] = {}
    for package in ("jax", "jaxlib", "bayesnf"):
        try:
            report["versions"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    report["memory_env"] = {k:os.environ.get(k) for k in (
        "XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_CLIENT_MEM_FRACTION",
        "XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_ALLOCATOR")}
    try:
        bound = inspect.signature(model.fit).bind(*args, **kwargs)
        bound.apply_defaults()
        report["fit_settings"] = {k: bound.arguments[k] for k in (
            "ensemble_size","num_epochs","batch_size","num_splits","learning_rate")
            if k in bound.arguments}
        table = args[0] if args else kwargs.get("table")
        if table is not None:
            report["rows"] = len(table)
    except (ValueError, TypeError, AttributeError):
        pass
    # Do not change the allocator, call model.fit twice, or reset model weights.
    report["jax_before_GiB"] = jax_memory()
    stop = threading.Event()
    state = {"gpu_peak":0, "rss_peak":0, "count":0, "failures":0, "max_gap":0.0, "last":None}
    def sample():
        used = int(smi("memory.used")[0])
        rss = proc.memory_info().rss
        now = time.perf_counter()
        if state["last"] is not None:
            state["max_gap"] = max(state["max_gap"], now - state["last"])
        state.update(last=now, gpu_peak=max(state["gpu_peak"],used),
                     rss_peak=max(state["rss_peak"],rss), count=state["count"]+1)
        return used, rss

    def watch():
        while not stop.wait(0.5):
            try:
                sample()
            except Exception as exc:
                state["failures"] += 1
                report["last_sampling_error"] = str(exc)

    gpu0, rss0 = sample()
    report["gpu_baseline_MiB"] = gpu0
    report["python_rss_baseline_GiB"] = round(rss0/2**30,4)
    print("GPU:", name, "|", report.get("fit_settings", {}), flush=True)
    print("Sampling device memory and Python RSS during fit.", flush=True)
    start = dt.datetime.now(dt.timezone.utc)
    report["started_utc"] = start.isoformat()
    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    t0 = time.perf_counter()
    report["status"] = "incomplete"
    try:
        result = model.fit(*args, **kwargs)
        # Ensure asynchronous JAX work on returned parameters and losses is finished.
        jax.block_until_ready((result.params_, result.losses_))
        report["status"] = "complete"
    finally:
        elapsed = time.perf_counter() - t0
        stop.set()
        thread.join()
        try:
            sample()
        except Exception as exc:
            state["failures"] += 1
            report["last_sampling_error"] = str(exc)
        report.update(fit_seconds=round(elapsed,3), samples=state["count"],
                      failed_samples=state["failures"], max_sample_gap_seconds=round(state["max_gap"],3),
                      gpu_device_peak_sampled_MiB=state["gpu_peak"],
                      gpu_device_peak_sampled_GiB=round(state["gpu_peak"]/1024,4),
                      python_rss_peak_sampled_GiB=round(state["rss_peak"]/2**30,4),
                      jax_after_GiB=jax_memory())
        print(f"Status {report['status']} | fit {elapsed:.2f} s ({elapsed/3600:.3f} h)")
        print(f"Device memory {state['gpu_peak']/1024:.3f} GiB peak, {gpu0/1024:.3f} GiB baseline")
        print(f"Python RSS {state['rss_peak']/2**30:.3f} GiB peak, {rss0/2**30:.3f} GiB baseline")
        print(f"Samples {state['count']}, failures {state['failures']}, max gap {state['max_gap']:.2f} s")
        if state["count"]<3:
            print("Too few samples to report peak usage.")
        if "peak_bytes_in_use" in report["jax_after_GiB"]:
            print("JAX allocator lifetime peak (GiB)", report["jax_after_GiB"]["peak_bytes_in_use"])
        folder = Path("work")
        path = folder / ("PMF_fit_" + start.strftime("%Y%m%dT%H%M%S_%fZ") + ".json")
        try:
            folder.mkdir(exist_ok=True)
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2,default=str),encoding="utf-8")
            print("Saved profile to", path)
        except OSError:
            print("Unable to write profile", json.dumps(report, ensure_ascii=False, default=str))
    return result
