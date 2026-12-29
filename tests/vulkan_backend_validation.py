#!/usr/bin/env python3
"""Validate the integrated Vulkan fallback against the threaded CPU path."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


def invoke(fastsasa: Path, root: Path, backend: str, *arguments: str,
           extra_environment: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["FASTSASA_BACKEND"] = backend
    if extra_environment:
        environment.update(extra_environment)
    return subprocess.run(
        [str(fastsasa), *arguments],
        cwd=root,
        env=environment,
        text=True,
        capture_output=True,
    )


def run(fastsasa: Path, root: Path, backend: str, *arguments: str) -> dict:
    process = invoke(fastsasa, root, backend, *arguments)
    if process.returncode != 0:
        raise RuntimeError(process.stderr or process.stdout)
    return json.loads(process.stdout)


def close(
    label: str,
    expected: float,
    actual: float,
    absolute_tolerance: float,
    relative_tolerance: float = 0.0,
) -> None:
    difference = abs(expected - actual)
    tolerance = max(absolute_tolerance, abs(expected) * relative_tolerance)
    if difference > tolerance:
        raise RuntimeError(
            f"{label}: {actual:.12f} vs {expected:.12f}; "
            f"difference {difference:.6g} exceeds {tolerance:.6g}"
        )


def close_atoms(label: str, expected: dict, actual: dict,
                absolute_tolerance: float, relative_tolerance: float = 0.0) -> None:
    expected_atoms = expected.get("atoms", [])
    actual_atoms = actual.get("atoms", [])
    if len(expected_atoms) != len(actual_atoms):
        raise RuntimeError(f"{label}: atom count mismatch")
    for index, (expected_atom, actual_atom) in enumerate(zip(expected_atoms, actual_atoms)):
        close(f"{label} atom {index}", float(expected_atom["sasa"]),
              float(actual_atom["sasa"]), absolute_tolerance,
              relative_tolerance)


def check_fp64_shader_tuning(fastsasa: Path, root: Path, scratch: Path) -> None:
    """FP64 trajectories pick the mask or reference SR shaders by timing both
    at run time; the per-frame results must not depend on that choice."""
    import struct

    atoms = [(float(line[30:38]), float(line[38:46]), float(line[46:54]))
             for line in (root / "tests/data/1ubq.pdb").read_text().splitlines()
             if line.startswith(("ATOM", "HETATM"))]
    # 880 frames of 602 atoms pass the 512k centre-frame setup gate.
    n_frames = 880
    trajectory = scratch / "tuning.dcd"

    def record(handle, payload: bytes) -> None:
        handle.write(struct.pack("<i", len(payload)) + payload + struct.pack("<i", len(payload)))

    with trajectory.open("wb") as handle:
        header = bytearray(84)
        header[:4] = b"CORD"
        struct.pack_into("<i", header, 4, n_frames)
        record(handle, bytes(header))
        record(handle, struct.pack("<i", 1) + b"FastSASA shader tuning".ljust(80))
        record(handle, struct.pack("<i", len(atoms)))
        for frame in range(n_frames):
            shift = 0.05 * (frame % 7)
            for axis in range(3):
                record(handle, struct.pack(f"<{len(atoms)}f",
                                           *(xyz[axis] + (shift if index % 3 == axis else 0.0)
                                             for index, xyz in enumerate(atoms))))
    results = {}
    for mode in ("reference", "mask", "tuned", "certified"):
        extra = {"FASTSASA_MASK_MIN_CENTERS": "1"}
        if mode == "certified":
            extra["FASTSASA_TEST_VULKAN_NO_FP64"] = "1"
        elif mode != "tuned":
            extra["FASTSASA_VK_SR_KERNEL"] = mode
        process = invoke(fastsasa, root, "vulkan", "trajectory", "--topology", "tests/data/1ubq.pdb",
                         "--trajectory", str(trajectory), "--precision", "fp64",
                         extra_environment=extra)
        if process.returncode != 0:
            raise RuntimeError(process.stderr or process.stdout)
        results[mode] = [line.split(",")[1] for line in process.stdout.splitlines()[1:] if line]
    if len(results["reference"]) != n_frames or \
            any(results[mode] != results["reference"] for mode in results):
        raise RuntimeError("FP64 Vulkan trajectory results depend on the SR shader choice")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fastsasa", required=True, type=Path)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--allow-missing-device", action="store_true")
    args = parser.parse_args()
    structure = "tests/data/1ubq.pdb"

    common = ("--format", "json", "--select", "ca, name ca", structure)
    cpu_sr = run(args.fastsasa, args.repo_root, "cpu", "--shrake-rupley",
                 "--resolution", "100", *common)
    try:
        vk_sr = run(args.fastsasa, args.repo_root, "vulkan", "--shrake-rupley",
                    "--resolution", "100", "--precision", "fp64",
                    "--no-cpu-fallback", *common)
    except RuntimeError as error:
        if args.allow_missing_device:
            print(f"fastsasa_vulkan_backend_validation,status,skip,detail,{error}")
            return 77
        raise
    close("SR FP64 total", cpu_sr["total_sasa"], vk_sr["total_sasa"], 1.0e-9)
    close("SR selection", cpu_sr["selections"][0]["sasa"],
          vk_sr["selections"][0]["sasa"], 1.0e-9)
    close_atoms("SR FP64", cpu_sr, vk_sr, 1.0e-9)
    vk_sr_default = run(args.fastsasa, args.repo_root, "vulkan", "--shrake-rupley",
                        "--resolution", "100", "--no-cpu-fallback", *common)
    close("SR default is FP64", vk_sr["total_sasa"],
          vk_sr_default["total_sasa"], 0.0)

    vk_sr_fp32 = run(args.fastsasa, args.repo_root, "vulkan", "--shrake-rupley",
                     "--resolution", "100", "--precision", "fp32",
                     "--no-cpu-fallback", *common)
    close("SR FP32 total", cpu_sr["total_sasa"], vk_sr_fp32["total_sasa"],
          1.0e-2, 1.0e-4)

    cpu_lr = run(args.fastsasa, args.repo_root, "cpu", "--lee-richards",
                 "--resolution", "20", *common)
    vk_lr = run(args.fastsasa, args.repo_root, "vulkan", "--lee-richards",
                "--resolution", "20", "--precision", "fp64",
                "--no-cpu-fallback", *common)
    close("LR FP64 total", cpu_lr["total_sasa"], vk_lr["total_sasa"],
          1.0e-8, 1.0e-12)
    close("LR FP64 selection", cpu_lr["selections"][0]["sasa"],
          vk_lr["selections"][0]["sasa"], 1.0e-9, 1.0e-12)
    close_atoms("LR FP64", cpu_lr, vk_lr, 1.0e-9, 1.0e-12)
    vk_lr_default = run(args.fastsasa, args.repo_root, "vulkan", "--lee-richards",
                        "--resolution", "20", "--no-cpu-fallback", *common)
    close("LR default is FP64", vk_lr["total_sasa"],
          vk_lr_default["total_sasa"], 0.0)

    vk_lr_fp32 = run(args.fastsasa, args.repo_root, "vulkan", "--lee-richards",
                     "--resolution", "20", "--precision", "fp32",
                     "--no-cpu-fallback", *common)
    close("LR FP32 total", cpu_lr["total_sasa"], vk_lr_fp32["total_sasa"],
          2.0e-2, 1.0e-4)

    # Without shaderFloat64, FP64 Shrake-Rupley comes from FP32 shaders that
    # hand every atom they cannot settle to the CPU reference; Lee-Richards
    # needs the feature and is refused when Vulkan is requested by name.
    no_fp64 = {"FASTSASA_TEST_VULKAN_NO_FP64": "1"}
    for kernel in ("mask", "reference"):
        certified = invoke(
            args.fastsasa, args.repo_root, "vulkan", "--shrake-rupley", "--resolution", "100",
            "--precision", "fp64", "--no-cpu-fallback", *common,
            extra_environment={**no_fp64, "FASTSASA_VK_SR_KERNEL": kernel},
        )
        if certified.returncode != 0:
            raise RuntimeError(certified.stderr or certified.stdout)
        certified_result = json.loads(certified.stdout)
        close(f"SR FP64 without shaderFloat64 ({kernel})", vk_sr["total_sasa"],
              certified_result["total_sasa"], 0.0)
        close_atoms(f"SR FP64 without shaderFloat64 ({kernel})", vk_sr, certified_result, 0.0)
    explicit_lr = invoke(
        args.fastsasa, args.repo_root, "vulkan", "--lee-richards",
        "--precision", "fp64", "--no-cpu-fallback", *common,
        extra_environment=no_fp64,
    )
    if explicit_lr.returncode == 0 or "shaderFloat64" not in explicit_lr.stderr:
        raise RuntimeError("explicit Vulkan FP64 Lee-Richards did not report missing shaderFloat64")

    explicit_fp32 = invoke(
        args.fastsasa, args.repo_root, "vulkan", "--shrake-rupley",
        "--precision", "fp32", "--no-cpu-fallback", *common,
        extra_environment=no_fp64,
    )
    if explicit_fp32.returncode != 0:
        raise RuntimeError(explicit_fp32.stderr or explicit_fp32.stdout)

    for algorithm, resolution, expected in (("--shrake-rupley", "100", cpu_sr), ("--lee-richards", "20", cpu_lr)):
        automatic = invoke(
            args.fastsasa, args.repo_root, "auto", algorithm, "--resolution", resolution,
            "--precision", "fp64", *common,
            extra_environment={"FASTSASA_TEST_DISABLE_CUDA": "1", **no_fp64},
        )
        if automatic.returncode != 0:
            raise RuntimeError(automatic.stderr or automatic.stdout)
        close(f"automatic selection without shaderFloat64 ({algorithm})", expected["total_sasa"],
              json.loads(automatic.stdout)["total_sasa"], 1.0e-9)

    for value, message in (("999", "out of range"), ("gpu", "must be a device index")):
        bad_device = invoke(args.fastsasa, args.repo_root, "vulkan", "--no-cpu-fallback", *common,
                            extra_environment={"FASTSASA_VK_DEVICE": value})
        if bad_device.returncode == 0 or message not in bad_device.stderr:
            raise RuntimeError(f"FASTSASA_VK_DEVICE={value} was not rejected")

    bad_precision = invoke(args.fastsasa, args.repo_root, "vulkan",
                           "--precision", "fp16", *common)
    if bad_precision.returncode == 0 or "--precision" not in bad_precision.stderr:
        raise RuntimeError("invalid --precision value was not rejected")

    bad_backend = invoke(args.fastsasa, args.repo_root, "auto",
                         "--backend", "metal", *common)
    if bad_backend.returncode == 0 or "--backend" not in bad_backend.stderr:
        raise RuntimeError("invalid --backend value was not rejected")

    bad_backend_env = invoke(args.fastsasa, args.repo_root, "opencl",
                             "--no-cpu-fallback", *common)
    if bad_backend_env.returncode == 0 or "FASTSASA_BACKEND" not in bad_backend_env.stderr:
        raise RuntimeError("invalid FASTSASA_BACKEND value was not rejected")

    flag_vulkan = run(args.fastsasa, args.repo_root, "auto", "--backend", "vulkan",
                      "--shrake-rupley", "--resolution", "100",
                      "--no-cpu-fallback", *common)
    close("--backend vulkan matches env selection", vk_sr["total_sasa"],
          flag_vulkan["total_sasa"], 0.0)

    import tempfile
    with tempfile.TemporaryDirectory() as scratch:
        check_fp64_shader_tuning(args.fastsasa, args.repo_root, Path(scratch))

    print(
        "fastsasa_vulkan_backend_validation,status,pass,"
        f"sr_total,{vk_sr['total_sasa']:.9f},"
        f"lr_total,{vk_lr['total_sasa']:.9f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
