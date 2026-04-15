from __future__ import annotations

import h5py
import numpy as np
from scipy import sparse

from binsparse import _cli
from binsparse import read_hdf5
from binsparse import write_hdf5


def _write_canonical(path, matrix, pattern, *, field: str, structure: str, is_iso: bool) -> None:
    with h5py.File(path, "w") as handle:
        handle.create_dataset("matrix", data=matrix, compression="gzip", compression_opts=1)
        handle.create_dataset("pattern", data=pattern, compression="gzip", compression_opts=1)
        handle.attrs["canonical_format_version"] = "1"
        handle.attrs["name"] = "test"
        handle.attrs["source_field"] = field
        handle.attrs["source_symmetry"] = "general" if structure == "general" else "symmetric"
        handle.attrs["structure"] = structure
        handle.attrs["is_iso"] = int(is_iso)


def test_check_canonical_equivalence_understands_symmetric_pattern(tmp_path):
    canonical_path = tmp_path / "canonical.h5"
    matrix = np.array(
        [
            [0, 1, 0],
            [1, 0, 1],
            [0, 1, 0],
        ],
        dtype=np.uint8,
    )
    pattern = matrix.copy()
    _write_canonical(
        canonical_path,
        matrix,
        pattern,
        field="pattern",
        structure="symmetric_lower",
        is_iso=True,
    )

    binsparse_path = tmp_path / "matrix.bsp.h5"
    sparse_matrix = sparse.coo_matrix(np.tril(matrix).astype(bool))
    write_hdf5(
        binsparse_path,
        sparse_matrix,
        format_name="CSR",
        structure="symmetric_lower",
        is_iso=True,
    )

    assert _cli.check_canonical_equivalence_main([str(canonical_path), str(binsparse_path)]) == 0


def test_canonical2bsp_main_preserves_structure_metadata(tmp_path):
    canonical_path = tmp_path / "canonical.h5"
    matrix = np.array(
        [
            [0, 2, 0],
            [2, 0, 1],
            [0, 1, 0],
        ],
        dtype=np.uint8,
    )
    pattern = (matrix != 0).astype(np.uint8)
    _write_canonical(
        canonical_path,
        matrix,
        pattern,
        field="integer",
        structure="symmetric_lower",
        is_iso=False,
    )

    binsparse_path = tmp_path / "matrix.bsp.h5"
    assert _cli.canonical2bsp_main([str(canonical_path), str(binsparse_path), "CSC"]) == 0
    assert _cli.check_canonical_equivalence_main([str(canonical_path), str(binsparse_path)]) == 0

    restored = read_hdf5(binsparse_path)
    assert restored.binsparse_structure == "symmetric_lower"
