"""Resumable multi-stream installer for CUDA PyTorch on local NVIDIA GPUs (e.g. RTX 4070 Laptop)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Optional, Tuple
import urllib.request


def _find_matching_torchvision_wheel(index_url: str, py_tag: str, tv_version: str) -> Tuple[str, Optional[str]]:
    """Find the torchvision wheel matching a specific torch minor version."""
    with urllib.request.urlopen(index_url, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    pattern = rf'href="([^"]*torchvision-{re.escape(tv_version)}[^"]*{re.escape(py_tag)}-{re.escape(py_tag)}-win_amd64\.whl[^"]*)"'
    matches = re.findall(pattern, html)
    if not matches:
        raise RuntimeError(f"Could not find torchvision {tv_version} wheel for {py_tag} at {index_url}")
    href = matches[-1]
    if "#sha256=" in href:
        url, sha = href.split("#sha256=", 1)
    else:
        url, sha = href, None
    return url, sha


def _find_latest_wheel(index_url: str, pkg_prefix: str, py_tag: str = "cp312") -> Tuple[str, Optional[str]]:
    with urllib.request.urlopen(index_url, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    pattern = rf'href="([^"]*{re.escape(pkg_prefix)}-[^"]*{re.escape(py_tag)}-{re.escape(py_tag)}-win_amd64\.whl[^"]*)"'
    matches = re.findall(pattern, html)
    if not matches and pkg_prefix == "torchvision":
        pattern_any = rf'href="([^"]*{re.escape(pkg_prefix)}-[^"]*{re.escape(py_tag)}-win_amd64\.whl[^"]*)"'
        matches = re.findall(pattern_any, html)
    if not matches:
        raise RuntimeError(f"Could not find {pkg_prefix} wheel for {py_tag} at {index_url}")
    href = matches[-1]
    if "#sha256=" in href:
        url, sha = href.split("#sha256=", 1)
    else:
        url, sha = href, None
    return url, sha


def _download_range_resumable(
    url: str,
    dest: Path,
    n_workers: int = 8,
    chunk_bytes: int = 4 * 1024 * 1024,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        total_len = int(resp.headers.get("Content-Length", "0"))
        accept_ranges = resp.headers.get("Accept-Ranges", "").lower()

    if total_len <= 0 or "bytes" not in accept_ranges:
        print(f"Downloading {dest.name} (single stream)...", flush=True)
        urllib.request.urlretrieve(url, dest)
        return dest

    part_dir = dest.parent / f".{dest.name}.parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    ranges = []
    part_size = max(chunk_bytes, (total_len + n_workers - 1) // n_workers)
    for idx, start in enumerate(range(0, total_len, part_size)):
        end = min(total_len - 1, start + part_size - 1)
        ranges.append((idx, start, end))

    print(
        f"Downloading {dest.name} ({total_len / (1024 ** 3):.2f} GB) across {len(ranges)} resumable streams...",
        flush=True,
    )

    def _fetch_part(item: Tuple[int, int, int]) -> None:
        idx, start, end = item
        expected = end - start + 1
        part_path = part_dir / f"part_{idx:03d}.bin"
        max_retries = 10
        for attempt in range(max_retries):
            existing = part_path.stat().st_size if part_path.exists() else 0
            if existing >= expected:
                return
            cur_start = start + existing
            mode = "ab" if existing > 0 else "wb"
            part_req = urllib.request.Request(url, headers={"Range": f"bytes={cur_start}-{end}"})
            try:
                with urllib.request.urlopen(part_req, timeout=60) as resp, part_path.open(mode) as out_fh:
                    while True:
                        buf = resp.read(256 * 1024)
                        if not buf:
                            break
                        out_fh.write(buf)
                return
            except (TimeoutError, OSError) as exc:
                # Chunks already received before the drop are on disk; the Range
                # request on the next attempt resumes from part_path size.
                if attempt == max_retries - 1:
                    raise
                wait_s = min(2 * (attempt + 1), 15)
                print(
                    f"  [retry {attempt + 1}/{max_retries}] part {idx:03d} after "
                    f"{existing / (1024 ** 2):.0f} MB: {exc}; resuming in {wait_s}s...",
                    flush=True,
                )
                time.sleep(wait_s)

    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        list(pool.map(_fetch_part, ranges))

    with dest.open("wb") as merged:
        for idx, _, _ in ranges:
            part_path = part_dir / f"part_{idx:03d}.bin"
            with part_path.open("rb") as pf:
                while True:
                    buf = pf.read(1024 * 1024)
                    if not buf:
                        break
                    merged.write(buf)

    for idx, _, _ in ranges:
        (part_dir / f"part_{idx:03d}.bin").unlink(missing_ok=True)
    try:
        part_dir.rmdir()
    except OSError:
        pass
    return dest


def _verify_sha256(path: Path, expected_sha: Optional[str]) -> None:
    if not expected_sha:
        return
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    actual = h.hexdigest()
    if actual.lower() != expected_sha.lower():
        raise RuntimeError(f"SHA256 mismatch for {path.name}: expected {expected_sha}, got {actual}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and install CUDA PyTorch into current Python env.")
    parser.add_argument("--cuda-tag", default="cu126", choices=["cu124", "cu126", "cu128"], help="PyTorch CUDA wheel tag.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel HTTP Range streams.")
    parser.add_argument("--wheel-dir", type=Path, default=Path(".cuda_wheels"), help="Temporary wheel download folder.")
    parser.add_argument("--keep-wheels", action="store_true", help="Keep downloaded .whl files after installation.")
    args = parser.parse_args()

    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    torch_idx = f"https://download.pytorch.org/whl/{args.cuda_tag}/torch/"
    tv_idx = f"https://download.pytorch.org/whl/{args.cuda_tag}/torchvision/"

    torch_url, torch_sha = _find_latest_wheel(torch_idx, "torch", py_tag=py_tag)

    # torchvision must match the torch minor version: torch 2.X <-> torchvision 0.(X+15).
    # Installing the newest torchvision against an older torch breaks its C++ ops
    # ("operator torchvision::nms does not exist") and every transformers import.
    tv_match = re.search(r"torch-(\d+)\.(\d+)\.(\d+)", torch_name)
    if not tv_match:
        raise RuntimeError(f"Could not parse torch version from wheel name: {torch_name}")
    tv_version = f"0.{int(tv_match.group(2)) + 15}"
    tv_url, tv_sha = _find_matching_torchvision_wheel(tv_idx, py_tag, tv_version)

    torch_name = torch_url.rsplit("/", 1)[-1].replace("%2B", "+")
    tv_name = tv_url.rsplit("/", 1)[-1].replace("%2B", "+")
    torch_whl = args.wheel_dir / torch_name
    tv_whl = args.wheel_dir / tv_name

    _download_range_resumable(torch_url, torch_whl, n_workers=max(1, int(args.workers)))
    _verify_sha256(torch_whl, torch_sha)
    _download_range_resumable(tv_url, tv_whl, n_workers=min(4, max(1, int(args.workers))))
    _verify_sha256(tv_whl, tv_sha)

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(torch_whl), str(tv_whl)],
        check=True,
    )

    if not args.keep_wheels:
        torch_whl.unlink(missing_ok=True)
        tv_whl.unlink(missing_ok=True)

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), "
            "torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')",
        ],
        check=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
