from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from binsparse._canonical import canonical_equivalent
from binsparse._canonical import canonical_to_payload
from binsparse._canonical import read_canonical_hdf5
from binsparse._core import SparseMatrixPayload, canonicalize_coo, normalize_format
from binsparse._io.api import write_hdf5
from binsparse._io.methods import read_payload
from binsparse._matrix_market import read_matrix_market, write_matrix_market


def _split_file_and_dataset(value: str) -> tuple[str, str | None]:
    if ":" not in value:
        return value, None
    file_name, dataset = value.rsplit(":", maxsplit=1)
    return file_name, dataset or None


def _read_any(path_with_dataset: str) -> SparseMatrixPayload:
    file_name, dataset = _split_file_and_dataset(path_with_dataset)
    suffixes = Path(file_name).suffixes
    if suffixes[-2:] == [".bsp", ".h5"] or suffixes[-1:] == [".h5"] or suffixes[-1:] == [".hdf5"]:
        with h5py.File(file_name, "r") as handle:
            group = handle if dataset is None else handle[dataset]
            return read_payload(group)
    if Path(file_name).suffix == ".mtx":
        return read_matrix_market(file_name)
    raise ValueError(f"unsupported input file: {file_name}")


def _values_equal(left: np.ndarray, right: np.ndarray) -> bool:
    if left.dtype.kind in {"f", "c"} or right.dtype.kind in {"f", "c"}:
        return np.allclose(left, right)
    return np.array_equal(left, right)


def _equivalent(left: SparseMatrixPayload, right: SparseMatrixPayload) -> tuple[bool, str]:
    if tuple(left.matrix.shape) != tuple(right.matrix.shape):
        return False, f"shape mismatch: {left.matrix.shape} != {right.matrix.shape}"
    if left.structure != right.structure:
        return False, f"structure mismatch: {left.structure!r} != {right.structure!r}"
    if left.is_iso != right.is_iso:
        return False, f"iso mismatch: {left.is_iso} != {right.is_iso}"

    left_coo = canonicalize_coo(left.matrix)
    right_coo = canonicalize_coo(right.matrix)
    if left_coo.nnz != right_coo.nnz:
        return False, f"stored value mismatch: {left_coo.nnz} != {right_coo.nnz}"
    if not np.array_equal(left_coo.row, right_coo.row):
        return False, "row indices differ"
    if not np.array_equal(left_coo.col, right_coo.col):
        return False, "column indices differ"
    if not _values_equal(np.asarray(left_coo.data), np.asarray(right_coo.data)):
        return False, "stored values differ"
    return True, "OK"


def mtx2bsp_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert Matrix Market to binsparse HDF5.")
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("format", nargs="?", default="COO")
    parser.add_argument("compression_level", nargs="?", type=int, default=9)
    args = parser.parse_args(argv)

    payload = read_matrix_market(args.source)
    target_file, dataset = _split_file_and_dataset(args.target)
    dataset_kwargs: dict[str, object] = {}
    if args.compression_level > 0:
        dataset_kwargs = {"compression": "gzip", "compression_opts": args.compression_level}

    write_hdf5(
        target_file,
        payload.matrix,
        dataset=dataset,
        format_name=normalize_format(args.format),
        structure=payload.structure,
        is_iso=payload.is_iso,
        user_attributes=payload.user_attributes,
        dataset_kwargs=dataset_kwargs,
    )
    return 0


def bsp2mtx_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert binsparse HDF5 to Matrix Market.")
    parser.add_argument("source")
    parser.add_argument("target")
    args = parser.parse_args(argv)

    payload = _read_any(args.source)
    write_matrix_market(args.target, payload)
    return 0


def check_equivalence_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check whether two sparse matrix files are equivalent.")
    parser.add_argument("left")
    parser.add_argument("right")
    args = parser.parse_args(argv)

    equivalent, message = _equivalent(_read_any(args.left), _read_any(args.right))
    if not equivalent:
        print(message)
        return 1
    print("OK")
    return 0


def check_canonical_equivalence_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check whether a binsparse file matches a canonical dense HDF5 fixture."
    )
    parser.add_argument("canonical")
    parser.add_argument("binsparse")
    args = parser.parse_args(argv)

    equivalent, message = canonical_equivalent(
        _read_any(args.binsparse),
        read_canonical_hdf5(args.canonical),
    )
    if not equivalent:
        print(message)
        return 1
    print("OK")
    return 0


def canonical2bsp_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert canonical dense HDF5 to binsparse HDF5."
    )
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("format")
    parser.add_argument("compression_level", nargs="?", type=int, default=9)
    args = parser.parse_args(argv)

    canonical = read_canonical_hdf5(args.source)
    payload = canonical_to_payload(canonical, args.format)
    target_file, dataset = _split_file_and_dataset(args.target)
    dataset_kwargs: dict[str, object] = {}
    if args.compression_level > 0:
        dataset_kwargs = {"compression": "gzip", "compression_opts": args.compression_level}

    write_hdf5(
        target_file,
        payload.matrix,
        dataset=dataset,
        format_name=normalize_format(args.format),
        structure=payload.structure,
        is_iso=payload.is_iso,
        user_attributes=payload.user_attributes,
        dataset_kwargs=dataset_kwargs,
    )
    return 0
