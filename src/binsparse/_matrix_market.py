from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse

from binsparse._core import (
    BSP_TO_MM_STRUCTURE,
    MM_TO_BSP_STRUCTURE,
    SparseMatrixPayload,
    canonicalize_coo,
)


def _load_coordinate_body(handle, field_name: str, nnz: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if nnz == 0:
        return (
            np.asarray([], dtype=np.uint8),
            np.asarray([], dtype=np.uint8),
            np.asarray([], dtype=np.bool_ if field_name == "pattern" else np.float64),
        )

    dtype = np.int64 if field_name in {"pattern", "integer"} else np.float64
    loaded = np.loadtxt(handle, dtype=dtype, ndmin=2)
    if loaded.shape[0] != nnz:
        raise ValueError(f"Matrix Market header declared {nnz} entries, found {loaded.shape[0]}")

    rows = loaded[:, 0].astype(np.int64) - 1
    cols = loaded[:, 1].astype(np.int64) - 1

    if field_name == "pattern":
        values = np.ones(nnz, dtype=np.bool_)
    elif field_name == "integer":
        values = loaded[:, 2].astype(np.int64, copy=False)
        min_scalar = np.min_scalar_type(values.min() if values.size else 0)
        max_scalar = np.min_scalar_type(values.max() if values.size else 0)
        values = values.astype(np.promote_types(min_scalar, max_scalar), copy=False)
    elif field_name == "real":
        values = loaded[:, 2].astype(np.float64, copy=False)
    elif field_name == "complex":
        values = loaded[:, 2] + 1j * loaded[:, 3]
    else:
        raise NotImplementedError(f"unsupported Matrix Market field: {field_name}")

    max_index = int(max(rows.max() if rows.size else 0, cols.max() if cols.size else 0, 0))
    index_dtype = np.min_scalar_type(max_index)
    return (
        rows.astype(index_dtype, copy=False),
        cols.astype(index_dtype, copy=False),
        values,
    )


def _infer_structure(symmetry: str, rows: np.ndarray, cols: np.ndarray) -> str | None:
    default = MM_TO_BSP_STRUCTURE.get(symmetry)
    if default is None:
        return None

    lower = bool(np.all(rows >= cols))
    upper = bool(np.all(rows <= cols))
    if lower and not upper:
        return default
    if upper and not lower:
        return default.replace("_lower", "_upper")
    if lower and upper:
        return default
    raise ValueError(f"Matrix Market {symmetry} matrix must store a single triangle")


def read_matrix_market(path: str | Path) -> SparseMatrixPayload:
    """Read a Matrix Market coordinate file without expanding stored symmetry."""
    path = Path(path)
    with path.open() as handle:
        banner = handle.readline().strip().split()
        if len(banner) != 5 or banner[0] != "%%MatrixMarket" or banner[1] != "matrix":
            raise ValueError(f"{path} is not a Matrix Market file")

        storage = banner[2].lower()
        field_name = banner[3].lower()
        symmetry = banner[4].lower()
        if storage != "coordinate":
            raise NotImplementedError(f"unsupported Matrix Market storage: {storage}")

        comments: list[str] = []
        while True:
            line = handle.readline()
            if not line:
                raise ValueError("unexpected end of Matrix Market file")
            if not line.startswith("%"):
                break
            comments.append(line.rstrip("\n"))

        nrows, ncols, nnz = (int(value) for value in line.split())
        rows, cols, values = _load_coordinate_body(handle, field_name, nnz)
        order = np.lexsort((cols, rows))
        rows = rows[order]
        cols = cols[order]
        values = values[order]

    matrix = sparse.coo_matrix((values, (rows, cols)), shape=(nrows, ncols))
    return SparseMatrixPayload(
        matrix=canonicalize_coo(matrix),
        format="COO",
        structure=_infer_structure(symmetry, rows, cols),
        is_iso=field_name == "pattern",
        field=field_name,
        user_attributes={"comment": "\n".join(comments)} if comments else {},
    )


def write_matrix_market(path: str | Path, payload: SparseMatrixPayload) -> None:
    """Write a sparse matrix as a Matrix Market coordinate file."""
    coo = canonicalize_coo(payload.matrix)
    mm_structure = BSP_TO_MM_STRUCTURE[payload.structure]
    field_name = payload.field
    if field_name is None:
        if payload.is_iso:
            field_name = "pattern"
        elif np.issubdtype(coo.data.dtype, np.complexfloating):
            field_name = "complex"
        elif np.issubdtype(coo.data.dtype, np.integer) or np.issubdtype(coo.data.dtype, np.bool_):
            field_name = "integer"
        else:
            field_name = "real"

    path = Path(path)
    with path.open("w") as handle:
        handle.write(f"%%MatrixMarket matrix coordinate {field_name} {mm_structure}\n")
        comment = payload.user_attributes.get("comment")
        if isinstance(comment, str) and comment:
            for line in comment.splitlines():
                if line.startswith("%"):
                    handle.write(f"{line}\n")
                else:
                    handle.write(f"% {line}\n")
        handle.write(f"{coo.shape[0]} {coo.shape[1]} {coo.nnz}\n")

        rows = np.asarray(coo.row, dtype=np.int64) + 1
        cols = np.asarray(coo.col, dtype=np.int64) + 1

        if field_name == "pattern":
            rendered = np.column_stack((rows, cols))
            np.savetxt(handle, rendered, fmt="%d")
        elif field_name == "integer":
            rendered = np.column_stack((rows, cols, np.asarray(coo.data, dtype=np.int64)))
            np.savetxt(handle, rendered, fmt="%d")
        elif field_name == "real":
            rendered = np.column_stack((rows, cols, np.asarray(coo.data, dtype=np.float64)))
            np.savetxt(handle, rendered, fmt=["%d", "%d", "%.17g"])
        elif field_name == "complex":
            data = np.asarray(coo.data, dtype=np.complex128)
            rendered = np.column_stack((rows, cols, data.real, data.imag))
            np.savetxt(handle, rendered, fmt=["%d", "%d", "%.17g", "%.17g"])
        else:
            raise NotImplementedError(f"unsupported Matrix Market field: {field_name}")
