from __future__ import annotations

from dataclasses import dataclass, field as dc_field

import numpy as np
from scipy import sparse

SPEC_VERSION = "0.1"

COO_ALIASES = {"COO", "COOR", "COOC"}
SUPPORTED_READ_FORMATS = {"CSR", "CSC", "COO", "COOR", "COOC", "DCSR", "DCSC"}
SUPPORTED_WRITE_FORMATS = {"CSR", "CSC", "COO"}
SUPPORTED_STRUCTURES = {
    "general",
    "symmetric_lower",
    "symmetric_upper",
    "hermitian_lower",
    "hermitian_upper",
    "skew_symmetric_lower",
    "skew_symmetric_upper",
}
MM_TO_BSP_STRUCTURE = {
    "general": None,
    "symmetric": "symmetric_lower",
    "hermitian": "hermitian_lower",
    "skew-symmetric": "skew_symmetric_lower",
}
BSP_TO_MM_STRUCTURE = {
    None: "general",
    "general": "general",
    "symmetric_lower": "symmetric",
    "symmetric_upper": "symmetric",
    "hermitian_lower": "hermitian",
    "hermitian_upper": "hermitian",
    "skew_symmetric_lower": "skew-symmetric",
    "skew_symmetric_upper": "skew-symmetric",
}


@dataclass(slots=True)
class SparseMatrixPayload:
    matrix: sparse.spmatrix
    format: str
    structure: str | None = None
    is_iso: bool = False
    version: str = SPEC_VERSION
    field: str | None = None
    user_attributes: dict[str, object] = dc_field(default_factory=dict)


def normalize_format(format_name: str) -> str:
    normalized = format_name.upper()
    if normalized in COO_ALIASES:
        return "COO"
    return normalized


def normalize_structure(structure: str | None) -> str | None:
    if structure is None:
        return None
    normalized = structure.lower()
    if normalized == "general":
        return None
    if normalized not in SUPPORTED_STRUCTURES:
        raise NotImplementedError(f"unsupported matrix structure: {structure}")
    return normalized


def attach_metadata(matrix: sparse.spmatrix, payload: SparseMatrixPayload) -> sparse.spmatrix:
    matrix.binsparse = {
        "version": payload.version,
        "format": payload.format,
        "shape": list(payload.matrix.shape),
        "number_of_stored_values": int(payload.matrix.nnz),
        "structure": payload.structure,
        "is_iso": payload.is_iso,
        "field": payload.field,
    }
    matrix.binsparse_format = payload.format
    matrix.binsparse_structure = payload.structure
    matrix.binsparse_is_iso = payload.is_iso
    matrix.binsparse_user_attributes = dict(payload.user_attributes)
    return matrix


def canonicalize_coo(matrix: sparse.spmatrix) -> sparse.coo_matrix:
    coo = matrix.tocoo(copy=True)
    coo.sum_duplicates()
    order = np.lexsort((coo.col, coo.row))
    return sparse.coo_matrix(
        (coo.data[order], (coo.row[order], coo.col[order])),
        shape=coo.shape,
    )


def convert_to_format(matrix: sparse.spmatrix, format_name: str) -> sparse.spmatrix:
    normalized = normalize_format(format_name)
    if normalized == "CSR":
        return matrix.tocsr()
    if normalized == "CSC":
        return matrix.tocsc()
    if normalized == "COO":
        return matrix.tocoo(copy=True)
    raise NotImplementedError(f"unsupported write format: {format_name}")


def maybe_get_matrix_attr(matrix: sparse.spmatrix, attr_name: str, default):
    return getattr(matrix, attr_name, default)
