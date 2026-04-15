from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import h5py
from scipy import sparse

from binsparse._core import maybe_get_matrix_attr, normalize_format
from binsparse._io.methods import read_payload, write_group


def read(group) -> sparse.spmatrix:
    """Read a sparse matrix from a store group."""
    return read_payload(group).matrix


def write(
    store,
    key: str,
    x: sparse.spmatrix,
    *,
    format_name: str | None = None,
    structure: str | None = None,
    is_iso: bool | None = None,
    user_attributes: Mapping[str, object] = MappingProxyType({}),
    dataset_kwargs: Mapping = MappingProxyType({}),
) -> None:
    """Write a sparse matrix to a store group."""
    resolved_format = format_name
    if resolved_format is None:
        resolved_format = maybe_get_matrix_attr(x, "binsparse_format", None)
    if resolved_format is None:
        if isinstance(x, sparse.csr_matrix):
            resolved_format = "CSR"
        elif isinstance(x, sparse.csc_matrix):
            resolved_format = "CSC"
        elif isinstance(x, sparse.coo_matrix):
            resolved_format = "COO"
        else:
            resolved_format = "COO"

    resolved_structure = structure
    if resolved_structure is None:
        resolved_structure = maybe_get_matrix_attr(x, "binsparse_structure", None)

    resolved_is_iso = is_iso
    if resolved_is_iso is None:
        resolved_is_iso = bool(maybe_get_matrix_attr(x, "binsparse_is_iso", False))

    group = store.require_group(key)
    write_group(
        group,
        x,
        format_name=normalize_format(resolved_format),
        structure=resolved_structure,
        is_iso=resolved_is_iso,
        user_attributes=user_attributes,
        dataset_kwargs=dataset_kwargs,
    )


def read_hdf5(path: str | Path, dataset: str | None = None) -> sparse.spmatrix:
    """Read a sparse matrix from an HDF5 file."""
    with h5py.File(path, "r") as handle:
        group = handle if dataset is None else handle[dataset]
        return read(group)


def write_hdf5(
    path: str | Path,
    x: sparse.spmatrix,
    *,
    dataset: str | None = None,
    format_name: str | None = None,
    structure: str | None = None,
    is_iso: bool | None = None,
    user_attributes: Mapping[str, object] = MappingProxyType({}),
    dataset_kwargs: Mapping = MappingProxyType({}),
) -> None:
    """Write a sparse matrix to an HDF5 file."""
    mode = "w" if dataset is None else "a"
    with h5py.File(path, mode) as handle:
        group = handle if dataset is None else handle.require_group(dataset)
        resolved_format = format_name
        if resolved_format is None:
            resolved_format = maybe_get_matrix_attr(x, "binsparse_format", None) or "COO"
        resolved_structure = structure
        if resolved_structure is None:
            resolved_structure = maybe_get_matrix_attr(x, "binsparse_structure", None)
        resolved_is_iso = is_iso
        if resolved_is_iso is None:
            resolved_is_iso = bool(maybe_get_matrix_attr(x, "binsparse_is_iso", False))

        write_group(
            group,
            x,
            format_name=normalize_format(resolved_format),
            structure=resolved_structure,
            is_iso=resolved_is_iso,
            user_attributes=user_attributes,
            dataset_kwargs=dataset_kwargs,
        )
