"""CLI helper to download E-GMD and Slakh2100 with resume, skip-if-exists, and offline checks."""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests
import yaml
from tqdm import tqdm


@dataclass(frozen=True)
class DatasetSource:
    key: str
    name: str
    url: str
    archive_name: str
    extracted_dir: str
    approx_size_gb: float
    license_note: str


DATASET_SOURCES: dict[str, DatasetSource] = {
    "egmd": DatasetSource(
        key="egmd",
        name="E-GMD v1.0.0 (Magenta Expanded Groove MIDI Dataset)",
        url="https://storage.googleapis.com/magentadata/datasets/e-gmd/v1.0.0/e-gmd-v1.0.0.zip",
        archive_name="e-gmd-v1.0.0.zip",
        extracted_dir="e-gmd-v1.0.0",
        approx_size_gb=96.0,
        license_note="CC BY 4.0",
    ),
    "slakh": DatasetSource(
        key="slakh",
        name="Slakh2100 FLAC Redux (Zenodo)",
        url="https://zenodo.org/records/4599666/files/slakh2100_flac_redux.tar.gz?download=1",
        archive_name="slakh2100_flac_redux.tar.gz",
        extracted_dir="slakh2100_flac_redux",
        approx_size_gb=104.0,
        license_note="CC BY 4.0",
    ),
}


def check_disk_space_gb(target_dir: Path) -> float:
    target_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(str(target_dir))
    return float(usage.free) / (1024.0 ** 3)


def probe_url(url: str, timeout: float = 5.0) -> tuple[bool, int | None, str]:
    """Check remote URL reachability & Content-Length without failing when offline."""
    try:
        resp = requests.head(url, allow_redirects=True, timeout=timeout)
        if resp.status_code >= 400:
            return False, None, f"HTTP {resp.status_code}"
        length = resp.headers.get("Content-Length")
        size_bytes = int(length) if length and length.isdigit() else None
        return True, size_bytes, "reachable"
    except requests.RequestException as exc:
        return False, None, f"offline/unreachable ({exc.__class__.__name__})"


def download_with_resume(
    url: str,
    dest_path: Path,
    *,
    chunk_size: int = 1024 * 1024,
    timeout: float = 30.0,
) -> Path:
    """Download `url` to `dest_path`, resuming `.part` files when supported."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists():
        print(f"[skip] Archive already exists: {dest_path}")
        return dest_path

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    existing_bytes = part_path.stat().st_size if part_path.exists() else 0
    headers = {"Range": f"bytes={existing_bytes}-"} if existing_bytes > 0 else {}

    with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
        if resp.status_code == 416 and existing_bytes > 0:
            part_path.rename(dest_path)
            return dest_path
        resp.raise_for_status()

        is_resume = resp.status_code == 206 and existing_bytes > 0
        mode = "ab" if is_resume else "wb"
        initial = existing_bytes if is_resume else 0

        content_len = resp.headers.get("Content-Length")
        total = (initial + int(content_len)) if content_len and content_len.isdigit() else None

        with part_path.open(mode) as fh, tqdm(
            total=total,
            initial=initial,
            unit="B",
            unit_scale=True,
            desc=dest_path.name,
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    fh.write(chunk)
                    pbar.update(len(chunk))

    part_path.rename(dest_path)
    return dest_path


def extract_archive(archive_path: Path, output_dir: Path, expected_dir: str) -> Path:
    extracted_path = output_dir / expected_dir
    if extracted_path.exists() and any(extracted_path.iterdir()):
        print(f"[skip] Extracted directory already exists: {extracted_path}")
        return extracted_path

    print(f"[extract] Extracting {archive_path} -> {output_dir}")
    if archive_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(str(archive_path), "r") as zf:
            zf.extractall(path=str(output_dir))
    else:
        with tarfile.open(str(archive_path), "r:gz") as tf:
            tf.extractall(path=str(output_dir), filter="data")
    return extracted_path


def _default_datasets_dir() -> Path:
    cfg_path = Path("config/default.yaml")
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        return Path(cfg.get("training", {}).get("datasets_dir", "./data/datasets"))
    return Path("./data/datasets")


def run_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download E-GMD and/or Slakh2100 datasets")
    parser.add_argument(
        "--dataset",
        choices=["egmd", "slakh", "all"],
        default="egmd",
        help="Dataset to download or check",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_default_datasets_dir(),
        help="Root directory for datasets",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check disk space, local cache, and remote URLs without downloading (offline-safe)",
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="Download archives without extracting tar.gz",
    )
    args = parser.parse_args(argv)

    targets = ["egmd", "slakh"] if args.dataset == "all" else [args.dataset]
    free_gb = check_disk_space_gb(args.output_dir)
    print(f"Datasets dir: {args.output_dir.resolve()} (free disk: {free_gb:.1f} GB)")

    for key in targets:
        src = DATASET_SOURCES[key]
        archive_path = args.output_dir / src.archive_name
        extracted_path = args.output_dir / src.extracted_dir
        exists_local = extracted_path.exists() and any(extracted_path.iterdir())
        print(
            f"\n[{src.key}] {src.name} (~{src.approx_size_gb:.0f} GB, {src.license_note})\n"
            f"  URL: {src.url}\n"
            f"  Local extracted: {'PRESENT' if exists_local else 'missing'} ({extracted_path})\n"
            f"  Local archive:   {'PRESENT' if archive_path.exists() else 'missing'} ({archive_path})"
        )

        if args.check_only:
            ok, size_bytes, msg = probe_url(src.url)
            size_str = f"{size_bytes / (1024 ** 3):.2f} GB" if size_bytes else "unknown size"
            print(f"  Remote status:   {'OK' if ok else 'OFFLINE/WARN'} - {msg} ({size_str})")
            if free_gb < src.approx_size_gb and not exists_local:
                print(f"  Disk warning:    Need ~{src.approx_size_gb:.0f} GB free, found {free_gb:.1f} GB")
            continue

        if exists_local:
            print(f"[skip] {src.key} already extracted at {extracted_path}")
            continue

        try:
            download_with_resume(src.url, archive_path)
            if not args.no_extract:
                extract_archive(archive_path, args.output_dir, src.extracted_dir)
        except requests.RequestException as exc:
            print(f"[error] Download failed for {src.key}: {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
