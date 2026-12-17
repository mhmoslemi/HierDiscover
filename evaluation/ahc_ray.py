"""Keep AHC's Ray listeners out of Linux's ephemeral connection-port pool."""

from contextlib import contextmanager
from pathlib import Path


def worker_port_range(path=Path("/proc/sys/net/ipv4/ip_local_port_range")):
    low, high = map(int, Path(path).read_text().split())
    if not 1 <= low <= high <= 65535:
        raise ValueError("Invalid Linux ephemeral port range")
    ranges = [(10000, low - 1), (max(10000, high + 1), 65535)]
    first, last = max(ranges, key=lambda pair: pair[1] - pair[0])
    if last - first + 1 < 1024:
        raise RuntimeError("AHC needs a non-ephemeral port range for its Ray drivers and workers")
    return first, last


@contextmanager
def ray_pool(cpu_count, directory):
    import ray
    from ray._private.node import Node
    from ray._private.parameter import RayParams

    first, last = worker_port_range()
    # Pinned Ray 2.53 assigns this pool to drivers as well as task workers.
    # ray.init() does not expose these RayParams, so start the owned head here.
    parameters = RayParams(num_cpus=cpu_count, num_gpus=0, include_dashboard=False,
                           object_store_memory=256 * 1024 * 1024,
                           temp_dir=str(Path(directory) / "ray"),
                           min_worker_port=first, max_worker_port=last)
    node = Node(parameters, head=True, shutdown_at_exit=True, spawn_reaper=True)
    try:
        context = ray.init(address=node.address_info["gcs_address"], log_to_driver=False)
        print(f"[ahc] Ray driver/worker ports {first}-{last}; outside the ephemeral port range", flush=True)
        yield context.address_info["gcs_address"]
    finally:
        try:
            ray.shutdown()
        finally:
            node.kill_all_processes(check_alive=False, allow_graceful=True)
