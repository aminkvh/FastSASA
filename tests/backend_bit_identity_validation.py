#!/usr/bin/env python3
"""Bit-identity of the GPU FP64 backends against the CPU reference.

CUDA FP64 and Vulkan FP64 must reproduce the CPU backend's per-atom
Shrake-Rupley and Lee-Richards areas exactly (every double equal), for single
frames and for batches, including systems with near-duplicate atoms, touching
spheres and very large boxes, where rounding matters most. Each backend the
library offers on this machine is tested on its own, and the CPU's mask kernel
against its reference kernel.

Structures come from tests/data; coordinates and radii are taken from the
structure CLI's PDB export so every backend sees the CLI's own input.
"""
from __future__ import annotations

import argparse
import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

STRUCTURES = ["tests/data/1ubq.pdb", "tests/data/3bkr.pdb", "tests/data/2isk.pdb"]
CASES = [("SR", 64), ("SR", 100), ("SR", 255), ("SR", 500), ("LR", 10), ("LR", 20)]
ATOM_LINE = re.compile(r"(-?\d+\.\d{3})\s*(-?\d+\.\d{3})\s*(-?\d+\.\d{3})\s+(\d+\.\d{2})\s+(-?\d+\.\d{2})")


def load_structure(fastsasa: Path, path: str) -> tuple[np.ndarray, np.ndarray]:
    text = subprocess.run([str(fastsasa), "--format", "pdb", path],
                          capture_output=True, text=True, check=True).stdout
    xyz, radii = [], []
    for line in text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        match = ATOM_LINE.search(line)
        if match is None:
            raise SystemExit(f"unparseable PDB export line: {line!r}")
        xyz.append(tuple(float(match.group(i)) for i in (1, 2, 3)))
        radii.append(float(match.group(4)))
    return np.array(xyz), np.array(radii)


def per_atom(module, backend: str, algorithm: str, resolution: int,
             xyz: np.ndarray, radii: np.ndarray, library: str) -> tuple[np.ndarray, float]:
    os.environ["FASTSASA_BACKEND"] = backend
    engine = module.SasaEngine(library_path=library, precision="fp64")
    try:
        if engine.backend != backend:
            raise SystemExit(f"requested backend {backend} but got {engine.backend}")
        if algorithm == "SR":
            total, atom = engine.sasa(xyz, radii, probe_radius=1.4, n_points=resolution, atom_sasa=True)
        else:
            total, atom = engine.lee_richards(xyz, radii, probe_radius=1.4, n_slices=resolution, atom_sasa=True)
    finally:
        engine.close()
    return np.asarray(atom).reshape(-1), float(np.asarray(total).reshape(-1)[0])


def arc_overflow_system() -> tuple[np.ndarray, np.ndarray]:
    """A central atom inside a ring of 100 atoms in one plane: every slice
    through the ring needs more arcs than the GPU slice buffer (64) holds,
    so the GPU flags those atoms and the host recomputes them."""
    angles = np.linspace(0.0, 2.0 * np.pi, 100, endpoint=False)
    ring = np.stack([3.0 * np.cos(angles), 3.0 * np.sin(angles), np.zeros_like(angles)], axis=1)
    xyz = np.vstack([[0.0, 0.0, 0.0], ring, [[0.0, 0.0, 6.0]]])
    radii = np.concatenate([[1.8], np.full(100, 1.0), [1.5]])
    return xyz, radii


def coincident_overflow_system() -> tuple[np.ndarray, np.ndarray]:
    """A centre atom buried by a larger atom at exactly its position, after
    40 partly overlapping neighbours have filled the mask kernels' parking
    list (32 entries). The anchor atom fixes the grid origin at z = 0, so
    with cell = 2 * Rmax = 6.8 A the ring (z = 13) lies in the cell below the
    centre (z = 14) and is walked first. The reference buries every centre
    point; the mask kernels must decide the coincident atom exactly even
    when the list is full."""
    angles = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    ring = np.stack([3.0 * np.cos(angles), 3.0 * np.sin(angles), np.full(40, 13.0)], axis=1)
    centre = [[0.0, 0.0, 14.0]]
    xyz = np.vstack([centre, ring, centre, [[60.0, 0.0, 0.0]]])
    radii = np.concatenate([[1.5], np.full(40, 1.5), [2.0], [1.0]])
    return xyz, radii


def spread_copies(xyz: np.ndarray, radii: np.ndarray, copies: int, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Copies of one structure spread along x, so the system extent (and the
    magnitude of the GPU kernels' box-local float coordinates) is large while
    every neighbour distance stays that of the original structure."""
    shifted = [xyz + np.array([k * spacing, 0.0, 0.0]) for k in range(copies)]
    return np.vstack(shifted), np.tile(radii, copies)


def with_near_duplicates(xyz: np.ndarray, radii: np.ndarray, distance: float,
                         copies: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """The system plus copies of some atoms displaced by a fixed tiny distance."""
    rng = np.random.default_rng(int(round(-1000 * np.log10(distance))))
    source = rng.choice(len(xyz), min(copies, len(xyz)), replace=False)
    shift = rng.normal(size=(len(source), 3))
    shift *= distance / np.linalg.norm(shift, axis=1)[:, None]
    return np.vstack([xyz, xyz[source] + shift]), np.concatenate([radii, radii[source]])


def touching_pairs(module, pairs: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of spheres that touch in the direction of one of the 100 sample
    points, where rounding alone decides whether that point is buried. The
    reference skips neighbours that do not overlap; the GPUs must too."""
    rng = np.random.default_rng(1)
    points = np.asarray(module._cached_fibonacci_sphere_points(100)).reshape(-1, 3)
    first = rng.uniform(0.0, 20.0, (pairs, 3)) + np.arange(pairs)[:, None] * np.array([15.0, 0.0, 0.0])
    radii = rng.choice([1.5, 1.7, 1.8], 2 * pairs)
    expanded = radii + 1.4
    second = first + points[rng.integers(0, 100, pairs)] * (expanded[:pairs] + expanded[pairs:])[:, None]
    return np.vstack([first, second]), radii


def straddling_pairs(length: float, pairs: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """Overlapping pairs in a very long box, placed so that x / cell rounded to
    float puts the two atoms two cells apart when cells are only 0.1% wider
    than the reach. Such a pair must still be found."""
    rng = np.random.default_rng(3)
    radius, tries = 3.4, 400000
    cell = np.float32(np.float32(2.002) * np.float32(radius))
    left = np.floor(rng.uniform(0.5 * length, 0.98 * length, tries) / float(cell)) * float(cell)
    left -= rng.uniform(0.0, 0.06, tries) * length / 1e6
    gap = 2.0 * radius * (1.0 - 10.0 ** rng.uniform(-4.0, -2.0, tries))
    column = lambda v: np.floor(np.float32(v) / cell)
    hit = np.flatnonzero(column(left + gap) - column(left) >= 2)
    _, one_per_place = np.unique(np.floor(left[hit] / (8.0 * radius)), return_index=True)
    hit = hit[one_per_place][::2][:pairs]
    if len(hit) == 0:
        raise SystemExit(f"no straddling pairs in a {length:.0e} A box")
    x = np.concatenate([[0.0], left[hit], left[hit] + gap[hit]])
    return np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=1), np.full(len(x), radius - 1.4)


def batch_frames(xyz: np.ndarray, frames: int, rng: np.random.Generator) -> np.ndarray:
    """Jittered frames of very different extent: some translated far from the
    origin, some with one half of the atoms moved away from the other."""
    batch = xyz[None] + rng.normal(scale=0.2, size=(frames, len(xyz), 3))
    batch[1::4] += np.array([300.0, -700.0, 50.0])
    batch[2::5, : len(xyz) // 2] += np.array([90.0, 0.0, 40.0])
    return batch


def without_lee_richards(module, backends: list[str], library: str) -> set[str]:
    """Vulkan devices without shaderFloat64: exact FP64 Shrake-Rupley, no FP64 Lee-Richards."""
    refused = set()
    for backend in backends:
        try:
            per_atom(module, backend, "LR", 10, np.zeros((1, 3)), np.ones(1), library)
        except RuntimeError as error:
            if backend != "vulkan" or "shaderFloat64" not in str(error):
                raise
            refused.add(backend)
    return refused


def available_backends(module, library: str) -> list[str]:
    found = []
    for backend in ("cuda", "vulkan"):
        os.environ["FASTSASA_BACKEND"] = backend
        try:
            engine = module.SasaEngine(library_path=library, precision="fp64")
        except Exception:
            continue
        if engine.backend == backend:
            found.append(backend)
        engine.close()
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True)
    parser.add_argument("--python-dir", required=True)
    parser.add_argument("--fastsasa", required=True, type=Path)
    args = parser.parse_args()

    sys.path.insert(0, args.python_dir)
    module = importlib.import_module("fastsasa_native")
    gpu_backends = available_backends(module, args.library)
    if not gpu_backends:
        if os.environ.get("FASTSASA_REQUIRE_GPU_TESTS"):
            raise SystemExit("no CUDA or Vulkan device with FP64 support")
        print("fastsasa_backend_bit_identity,status,skip,reason,no GPU device")
        return 0
    os.environ["FASTSASA_CPU_KERNEL"] = "reference"
    no_lr = without_lee_richards(module, gpu_backends, args.library)

    def compare(backend: str, label: str, values: np.ndarray, reference: np.ndarray) -> None:
        differing = int(np.count_nonzero(values != reference))
        if differing:
            worst = float(np.max(np.abs(values - reference)))
            raise SystemExit(
                f"{backend} FP64 {label}: {differing} of {len(reference)} atoms differ "
                f"from the CPU reference (max |diff| {worst:.3e})")

    structures = {path: load_structure(args.fastsasa, path) for path in STRUCTURES}
    checked = 0
    references: dict = {}
    # Every SR kernel each backend can choose: the default policy, then the
    # mask kernels forced on for structures the policy would route elsewhere.
    for forced in (False, True):
        for name in ("FASTSASA_CUDA_SR_KERNEL", "FASTSASA_VK_SR_KERNEL"):
            if forced:
                os.environ[name] = "mask"
            else:
                os.environ.pop(name, None)
        for structure, (xyz, radii) in structures.items():
            for algorithm, resolution in CASES:
                if forced and algorithm != "SR":
                    continue
                key = (structure, algorithm, resolution)
                if key not in references:
                    references[key], _ = per_atom(module, "cpu", algorithm, resolution, xyz, radii, args.library)
                reference = references[key]
                for backend in gpu_backends:
                    if algorithm == "LR" and backend in no_lr:
                        continue
                    values, _ = per_atom(module, backend, algorithm, resolution, xyz, radii, args.library)
                    compare(backend, f"{algorithm}{resolution} on {structure}"
                            + (" (mask kernel forced)" if forced else ""), values, reference)
                    checked += 1

    # One context switching between kernels: a small structure (reference
    # kernel), a large one (mask kernel), more points than the mask kernel
    # supports, then the mask kernel again with its resources already bound.
    sequence = [(STRUCTURES[0], 100), (STRUCTURES[2], 100), (STRUCTURES[0], 1100), (STRUCTURES[2], 100)]
    for backend in gpu_backends:
        os.environ["FASTSASA_BACKEND"] = backend
        engine = module.SasaEngine(library_path=args.library, precision="fp64")
        try:
            for structure, resolution in sequence:
                xyz, radii = structures[structure]
                reference, _ = per_atom(module, "cpu", "SR", resolution, xyz, radii, args.library)
                _, values = engine.sasa(xyz, radii, probe_radius=1.4, n_points=resolution, atom_sasa=True)
                compare(backend, f"SR{resolution} on {structure} (reused context)",
                        np.asarray(values).reshape(-1), reference)
                checked += 1
        finally:
            engine.close()

    # Mask-kernel edge cases, kernels forced on: a coincident atom after the
    # parking list is full, a 3,000 A extent (large box-local floats), and
    # near-duplicate atoms, whose direction the floats cannot resolve, in both
    # a compact system and that extent.
    for name in ("FASTSASA_CUDA_SR_KERNEL", "FASTSASA_VK_SR_KERNEL"):
        os.environ[name] = "mask"
    edge_cases = {"coincident atom with a full parking list": coincident_overflow_system(),
                  "four 1UBQ copies over 3,000 A": spread_copies(*structures[STRUCTURES[0]], 4, 1000.0)}
    for distance in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
        edge_cases[f"2ISK with copies {distance:.0e} A apart"] = with_near_duplicates(*structures[STRUCTURES[2]], distance)
        edge_cases[f"1UBQ over 3,000 A with copies {distance:.0e} A apart"] = with_near_duplicates(
            *spread_copies(*structures[STRUCTURES[0]], 4, 1000.0), distance)
    # Closer still, and far from the origin, double precision cannot resolve
    # the direction either, so this concerns the CPU mask kernel as well.
    # Isolated pairs: no other atom hides the points whose fate rounding decides.
    alone = np.random.default_rng(1).uniform(0.0, 20.0, (400, 3)) + np.arange(400)[:, None] * np.array([20.0, 0.0, 0.0])
    for offset, distance in ((0.0, 1e-10), (0.0, 1e-12), (0.0, 1e-13), (1e3, 1e-12), (1e6, 1e-9), (1e6, 1e-10), (1e9, 1e-6)):
        edge_cases[f"pairs {distance:.0e} A apart at {offset:.0e} A"] = with_near_duplicates(
            alone + offset, np.full(400, 1.7), distance, 400)
    edge_cases["touching spheres"] = touching_pairs(module)
    for length in (4e5, 1e6):
        edge_cases[f"long box, pairs across cell borders in a {length:.0e} A box"] = straddling_pairs(length)
    # Every kernel that can produce an FP64 result: the CPU mask kernel, each
    # GPU, and Vulkan as on devices without shaderFloat64.
    variants = [("cpu", {"FASTSASA_CPU_KERNEL": "mask"}, "")] + [(backend, {}, "") for backend in gpu_backends]
    if "vulkan" in gpu_backends:
        variants.append(("vulkan", {"FASTSASA_VK_SR_FP64": "certified"}, ", certified FP32"))
        variants.append(("vulkan", {"FASTSASA_VK_SR_FP64": "certified", "FASTSASA_VK_SR_KERNEL": "reference"},
                         ", certified FP32, reference shader"))
    variants += [(backend, {f"FASTSASA_{'CUDA' if backend == 'cuda' else 'VK'}_SR_KERNEL": "reference"},
                  ", reference kernel") for backend in gpu_backends]
    for label, (xyz, radii) in edge_cases.items():
        points = 1000 if label.startswith("long box") else 100
        reference, _ = per_atom(module, "cpu", "SR", points, xyz, radii, args.library)
        for backend, settings, what in variants:
            saved = {name: os.environ.get(name) for name in settings}
            os.environ.update(settings)
            try:
                values, _ = per_atom(module, backend, "SR", points, xyz, radii, args.library)
            finally:
                for name, value in saved.items():
                    if value is None:
                        os.environ.pop(name)
                    else:
                        os.environ[name] = value
            compare(backend, f"SR{points} on {label}{what}", values, reference)
            checked += 1

    # Batches: many frames share a device launch. Frames differ widely in
    # extent, some atoms are near-duplicates, and the coordinates are either
    # exact in float (the compact upload) or not. Outputs in every shape the
    # library batches, against the CPU reference frame by frame.
    xyz, radii = with_near_duplicates(*structures[STRUCTURES[0]], 1e-4, 40)
    atoms = len(xyz)
    residues = np.arange(atoms) // 8
    masks = np.zeros(atoms, dtype=np.uint32)
    masks[100:160] = 1
    masks[150:200] |= 2
    os.environ["FASTSASA_BACKEND"] = "cpu"
    cpu = module.SasaEngine(library_path=args.library, precision="fp64")
    for forced in (False, True):
        for name in ("FASTSASA_CUDA_SR_KERNEL", "FASTSASA_VK_SR_KERNEL"):
            if forced:
                os.environ[name] = "mask"
            else:
                os.environ.pop(name, None)
        for points, frames, exact in ((64, 9, True), (100, 150, True), (100, 33, False), (255, 20, False),
                                      (1000, 12, True), (1100, 4, True)):
            batch = batch_frames(xyz, frames, np.random.default_rng(points + frames))
            if exact:
                batch = batch.astype(np.float32).astype(np.float64)
            _, reference = cpu.sasa(batch, radii, n_points=points, atom_sasa=True)
            grouped = cpu.sasa(batch, radii, n_points=points, residue_ids=residues)
            selected = cpu.sasa(batch, radii, n_points=points, selection_masks=masks)
            for backend in gpu_backends:
                os.environ["FASTSASA_BACKEND"] = backend
                engine = module.SasaEngine(library_path=args.library, precision="fp64")
                try:
                    what = f"SR{points}, batch of {frames}" + (" (mask kernel forced)" if forced else "")
                    total, atom = engine.sasa(batch, radii, n_points=points, atom_sasa=True)
                    compare(backend, what, np.asarray(atom).reshape(-1), np.asarray(reference).reshape(-1))
                    compare(backend, what + ", totals", np.asarray(total), np.asarray(grouped["total"]))
                    result = engine.sasa(batch, radii, n_points=points, residue_ids=residues)
                    compare(backend, what + ", residues", result["residue"].reshape(-1), grouped["residue"].reshape(-1))
                    result = engine.sasa(batch, radii, n_points=points, selection_masks=masks)
                    compare(backend, what + ", selections", result["selection"].reshape(-1), selected["selection"].reshape(-1))
                    single = np.concatenate([np.asarray(engine.sasa(batch[f], radii, n_points=points, atom_sasa=True)[1]).reshape(-1)
                                             for f in range(0, frames, 7)])
                    compare(backend, what + ", frames one by one", single, np.asarray(reference)[::7].reshape(-1))
                finally:
                    engine.close()
                checked += 5
    cpu.close()
    for name in ("FASTSASA_CPU_KERNEL", "FASTSASA_CUDA_SR_KERNEL", "FASTSASA_VK_SR_KERNEL"):
        os.environ.pop(name, None)

    # Lee-Richards arc overflow: FP64 stays bit-identical; FP32 recomputes
    # the flagged atoms too and stays within FP32 error.
    xyz, radii = arc_overflow_system()
    for slices in (10, 20):
        reference, reference_total = per_atom(module, "cpu", "LR", slices, xyz, radii, args.library)
        for backend in gpu_backends:
            if backend in no_lr:
                continue
            values, _ = per_atom(module, backend, "LR", slices, xyz, radii, args.library)
            compare(backend, f"LR{slices} on the arc-overflow ring", values, reference)
            os.environ["FASTSASA_BACKEND"] = backend
            engine = module.SasaEngine(library_path=args.library, precision="fp32")
            try:
                total, atom = engine.lee_richards(xyz, radii, probe_radius=1.4, n_slices=slices, atom_sasa=True)
            finally:
                engine.close()
            atom = np.asarray(atom).reshape(-1)
            worst = float(np.max(np.abs(atom - reference)))
            if not np.all(np.isfinite(atom)) or worst > 1e-3 * float(np.max(reference)):
                raise SystemExit(f"{backend} FP32 LR{slices} on the arc-overflow ring: max |diff| {worst:.3e}")
            checked += 2

    print(f"fastsasa_backend_bit_identity,status,pass,per_atom_cases,{checked},backends,{'+'.join(gpu_backends)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
