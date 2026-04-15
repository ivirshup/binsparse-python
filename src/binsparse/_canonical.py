from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

from binsparse._core import SparseMatrixPayload, canonicalize_coo, normalize_structure


@dataclass(slots=True)
class CanonicalMatrix:
    matrix: np.ndarray
    pattern: np.ndarray
    source_field: str
    structure: str | None
    is_iso: bool


def read_canonical_hdf5(path: str | Path) -> CanonicalMatrix:
    with h5py.File(path, "r") as handle:
        matrix = np.asarray(handle["matrix"][()])
        pattern = np.asarray(handle["pattern"][()], dtype=np.uint8)
        source_field = str(handle.attrs.get("source_field", "real")).lower()
        raw_structure = handle.attrs.get("structure", "general")
        structure = normalize_structure(str(raw_structure))
        is_iso = bool(int(handle.attrs.get("is_iso", 0)))

    if matrix.shape != pattern.shape:
        raise ValueError("canonical matrix and pattern datasets must have matching shapes")

    return CanonicalMatrix(
        matrix=matrix,
        pattern=pattern,
        source_field=source_field,
        structure=structure,
        is_iso=is_iso,
    )


def _storage_mask(canonical: CanonicalMatrix) -> np.ndarray:
    mask = canonical.pattern.astype(bool, copy=False)
    if canonical.structure is None:
        return mask
    nrows, ncols = mask.shape
    row_ids, col_ids = np.indices((nrows, ncols))
    if canonical.structure.endswith("_lower"):
        return mask & (row_ids >= col_ids)
    if canonical.structure.endswith("_upper"):
        return mask & (row_ids <= col_ids)
    raise NotImplementedError(f"unsupported canonical structure: {canonical.structure}")


def canonical_to_payload(canonical: CanonicalMatrix, format_name: str) -> SparseMatrixPayload:
    mask = _storage_mask(canonical)
    rows, cols = np.nonzero(mask)
    if canonical.source_field == "pattern":
        values = np.ones(rows.shape[0], dtype=np.bool_)
    else:
        values = np.asarray(canonical.matrix[rows, cols])

    matrix = sparse.coo_matrix((values, (rows, cols)), shape=canonical.matrix.shape)
    return SparseMatrixPayload(
        matrix=canonicalize_coo(matrix),
        format=format_name.upper(),
        structure=canonical.structure,
        is_iso=canonical.is_iso,
        field=canonical.source_field,
    )


def _expand_dense(
    matrix: np.ndarray,
    pattern: np.ndarray,
    row: int,
    col: int,
    value,
    structure: str | None,
) -> None:
    matrix[row, col] = matrix[row, col] + value
    pattern[row, col] = 1
    if structure is None or row == col:
        return
    if structure.startswith("symmetric_"):
        matrix[col, row] = matrix[col, row] + value
        pattern[col, row] = 1
        return
    if structure.startswith("hermitian_"):
        matrix[col, row] = matrix[col, row] + np.conjugate(value)
        pattern[col, row] = 1
        return
    if structure.startswith("skew_symmetric_"):
        matrix[col, row] = matrix[col, row] - value
        pattern[col, row] = 1
        return
    raise NotImplementedError(f"unsupported binsparse structure: {structure}")


def payload_to_canonical_dense(payload: SparseMatrixPayload) -> tuple[np.ndarray, np.ndarray]:
    coo = canonicalize_coo(payload.matrix)
    data = np.asarray(coo.data)
    matrix = np.zeros(coo.shape, dtype=data.dtype if data.size else np.float64)
    pattern = np.zeros(coo.shape, dtype=np.uint8)

    for row, col, value in zip(coo.row.tolist(), coo.col.tolist(), data.tolist(), strict=True):
        _expand_dense(matrix, pattern, row, col, value, payload.structure)

    return matrix, pattern


def canonical_equivalent(payload: SparseMatrixPayload, canonical: CanonicalMatrix) -> tuple[bool, str]:
    if tuple(payload.matrix.shape) != tuple(canonical.matrix.shape):
        return False, f"shape mismatch: {payload.matrix.shape} != {canonical.matrix.shape}"

    dense_matrix, dense_pattern = payload_to_canonical_dense(payload)
    if not np.array_equal(dense_pattern, canonical.pattern):
        return False, "dense pattern differs"
    if not np.array_equal(dense_matrix, canonical.matrix):
        return False, "dense values differ"
    return True, "OK"
