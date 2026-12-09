"""Prepare the paper's held-out datasets and report their six denoising metrics."""

import json
import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT_DATA_DIR = ROOT / ".runtime/denoising-report-data"
DATASETS = ("pbmc", "tabula")
SPLIT_SEED = 0  # OpenProblems' default used by the official benchmark notebook.


def _load_dataset(loader):
    import shutil
    import time
    import urllib.request
    from urllib.parse import urlsplit
    import scprep

    original = scprep.io.download.download_url
    def download(url, destination):
        # Figshare's cached redirects can contain expired object-store signatures.
        if urlsplit(url).hostname != "ndownloader.figshare.com":
            return original(url, destination)
        url += ("&" if "?" in url else "?") + f"denoising_prepare={time.time_ns()}"
        # scprep's hardcoded Mozilla/5.0 user-agent is rejected by this endpoint.
        request = urllib.request.Request(url, headers={"User-Agent": "HierDiscover-dataset-preparation/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            if isinstance(destination, (str, os.PathLike)):
                with open(destination, "wb") as output:
                    shutil.copyfileobj(response, output)
            else:
                shutil.copyfileobj(response, destination)
    scprep.io.download.download_url = download
    try:
        return loader(test=False)
    finally:
        scprep.io.download.download_url = original


def table_metrics(mse, poisson, baseline):
    mse, poisson = float(mse), float(poisson)
    if not math.isfinite(mse) or not math.isfinite(poisson):
        raise ValueError("Held-out metrics must be finite")
    mse_norm = (baseline["mse_none"] - mse) / (baseline["mse_none"] - baseline["mse_perfect"])
    poisson_norm = ((baseline["poisson_none"] - poisson)
                    / (baseline["poisson_none"] - baseline["poisson_perfect"]))
    return {"score": (mse_norm + poisson_norm) / 2, "mse": mse, "poisson": poisson}


def prepared_datasets(directory=REPORT_DATA_DIR):
    directory = Path(directory)
    datasets = {}
    for name in DATASETS:
        dataset = directory / name
        metadata = json.loads((dataset / "baseline.json").read_text())
        if metadata.get("split_seed") != SPLIT_SEED or metadata.get("version") != 1:
            raise ValueError(f"Wrong held-out dataset preparation: {dataset}")
        for field in ("train", "test"):
            if not (dataset / f"{field}.npy").is_file():
                raise FileNotFoundError(dataset / f"{field}.npy")
        baseline = metadata["baseline"]
        if not all(math.isfinite(float(value)) for value in baseline.values()):
            raise ValueError(f"Nonfinite normalization baseline: {dataset}")
        if (baseline["mse_none"] <= baseline["mse_perfect"]
                or baseline["poisson_none"] <= baseline["poisson_perfect"]):
            raise ValueError(f"Invalid normalization range: {dataset}")
        datasets[name] = metadata
    return datasets


def prepare_data(directory=REPORT_DATA_DIR):
    """Run once in eval_python, before model loading; never from a reporting job."""
    import gc
    import numpy as np
    import openproblems.data
    openproblems.data.no_cleanup()
    from openproblems.tasks.denoising.datasets.pbmc import pbmc
    from openproblems.tasks.denoising.datasets.tabula_muris_senis import tabula_muris_senis_lung_random
    from examples.denoising.utils import evaluate_mse, evaluate_poisson

    directory = Path(directory)
    for name, loader in (("pbmc", pbmc), ("tabula", tabula_muris_senis_lung_random)):
        dataset = directory / name
        if (dataset / "baseline.json").is_file() and all(
                (dataset / f"{field}.npy").is_file() for field in ("train", "test")):
            print(f"[denoising-report] reusing prepared {name}", flush=True)
            continue
        print(f"[denoising-report] preparing {name}: download/cache and fixed split", flush=True)
        dataset.mkdir(parents=True, exist_ok=True)
        adata = _load_dataset(loader)
        train = adata.obsm["train"].toarray()
        test = adata.obsm["test"].toarray()
        baseline = {
            "mse_none": float(evaluate_mse(test, train)),
            "mse_perfect": float(evaluate_mse(test, test)),
            "poisson_none": float(evaluate_poisson(train, test, train)),
            "poisson_perfect": float(evaluate_poisson(train, test, test)),
        }
        for field, array in (("train", train), ("test", test)):
            target = dataset / f"{field}.npy"
            temporary = target.with_suffix(".npy.tmp")
            with temporary.open("wb") as output:
                np.save(output, array, allow_pickle=False)
            temporary.replace(target)
        metadata = {"version": 1, "split_seed": SPLIT_SEED,
                    "shape": list(train.shape), "baseline": baseline}
        target = dataset / "baseline.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        temporary.replace(target)
        print(f"[denoising-report] {name} ready: {train.shape}", flush=True)
        del adata, train, test
        gc.collect()
    prepared_datasets(directory)


def reporting_program(code, cfg, dataset):
    from generation.output_validation import ttt_ac1_program
    from problems.base import ParentContext
    from problems.denoising import Denoising

    dataset = Path(dataset)
    if code.lstrip().startswith("```python"):
        code = ttt_ac1_program(code) or code
    driver = f'''
def run_denoising_eval(magic_denoise_fn, seed=42):
    from openproblems.tasks.denoising.metrics.mse import mse
    from openproblems.tasks.denoising.metrics.poisson import poisson
    X_train = np.load({str(dataset / 'train.npy')!r}, allow_pickle=False)
    X_test = np.load({str(dataset / 'test.npy')!r}, allow_pickle=False)
    adata = anndata.AnnData(shape=X_train.shape)
    adata.obsm["train"] = scipy.sparse.csr_matrix(X_train)
    adata.obsm["test"] = scipy.sparse.csr_matrix(X_test)
    del X_train, X_test
    adata.obsm["denoised"] = magic_denoise_fn(scprep.utils.toarray(adata.obsm["train"]), verbose=True)
    return float(mse(adata)), float(poisson(adata))
'''
    problem = Denoising(vars(cfg))
    return problem.preprocess(code, ParentContext(), evaluation_driver=driver)


def main():
    import argparse
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", required=True,
                        help="Download/cache PBMC and Tabula, their fixed splits, and normalization baselines")
    parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    REPORT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with (REPORT_DATA_DIR / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare_data()


if __name__ == "__main__":
    main()
