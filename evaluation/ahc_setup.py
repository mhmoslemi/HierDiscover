"""Download only the checksum-pinned official AHC inputs and Linux testers."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import urllib.request
import zipfile

from evaluation.ahc_assets import SOURCE, cache_directory, verify_cache, verify_sources


def prepare_cache(archive=None):
    verify_sources()
    manifest = json.loads((SOURCE / "cache_manifest.json").read_text())
    destination = cache_directory()
    with tempfile.TemporaryDirectory(prefix="ahc-download-") as temporary:
        if archive is None:
            archive = Path(temporary, "cache.zip")
            with urllib.request.urlopen(manifest["url"], timeout=120) as response, archive.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
        else:
            archive = Path(archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest["archive_sha256"]:
            raise RuntimeError("Official cache archive checksum changed; refusing to change the benchmark")
        with zipfile.ZipFile(archive) as source:
            # Extract an explicit allowlist, never arbitrary zip members.
            for entry in manifest["problems"].values():
                for relative, digest in entry["files"].items():
                    content = source.read("cache/" + relative)
                    if hashlib.sha256(content).hexdigest() != digest:
                        raise RuntimeError(f"Archive asset checksum mismatch: {relative}")
                    path = destination / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if path.exists() and path.read_bytes() != content:
                        raise RuntimeError(f"Existing cache differs: {path}; choose a clean ALE_BENCH_CACHE directory")
                    path.write_bytes(content)
                    if relative.startswith("tester_binaries/"):
                        path.chmod(0o755)
    for problem in manifest["problems"]:
        verify_cache(problem)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use an already downloaded official cache zip")
    args = parser.parse_args()
    print(f"Verified AHC039/AHC058 caches: {prepare_cache(args.archive)}")
