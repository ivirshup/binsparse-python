from __future__ import annotations

from pathlib import Path

import h5py
import pytest
import zarr
from scipy import sparse

import binsparse
from binsparse import _cli
from binsparse._core import canonicalize_coo
from binsparse._matrix_market import read_matrix_market
from binsparse._testing import assert_equal
from binsparse._io.utils import read_attr


def test_package_has_version():
    assert binsparse.__version__ is not None


@pytest.fixture(params=["h5", "zarr"])
def store(request, tmp_path):
    store_str = request.param
    if store_str == "h5":
        return h5py.File(tmp_path / "tmp.h5", "w")["/"]
    return zarr.group()


@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
def test_basic_roundtrip(store, fmt):
    orig = sparse.random(100, 100, density=0.1, format=fmt)
    binsparse.write(store, "X", orig)
    from_disk = binsparse.read(store["X"])

    if fmt == "coo":
        orig = canonicalize_coo(orig)
        from_disk = canonicalize_coo(from_disk)
    assert_equal(orig, from_disk)


@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
def test_metadata(store, fmt):
    from binsparse._io.utils import read_attr

    orig = sparse.random(100, 100, density=0.1, format=fmt)
    binsparse.write(store, "X", orig)
    document = read_attr(store["X"], "binsparse")
    metadata = document["binsparse"]

    assert metadata["version"] == "0.1"
    assert metadata["format"] == fmt.upper()
    assert metadata["shape"] == list(orig.shape)
    assert metadata["number_of_stored_values"] == orig.nnz


def test_hdf5_nested_descriptor_and_iso_structure(tmp_path):
    path = tmp_path / "fixture.h5"
    with h5py.File(path, "w") as handle:
        handle.attrs["binsparse"] = """{
          "binsparse": {
            "version": "0.1",
            "format": "COOR",
            "shape": [3, 3],
            "number_of_stored_values": 2,
            "data_types": {
              "values": "iso[bint8]",
              "indices_0": "uint8",
              "indices_1": "uint8"
            },
            "structure": "symmetric_lower"
          },
          "comment": "example"
        }"""
        handle.create_dataset("indices_0", data=[1, 2], dtype="uint8")
        handle.create_dataset("indices_1", data=[0, 2], dtype="uint8")
        handle.create_dataset("values", data=[1], dtype="int8")

    matrix = binsparse.read_hdf5(path)
    assert matrix.binsparse_structure == "symmetric_lower"
    assert matrix.binsparse_is_iso is True
    assert matrix.nnz == 2
    assert matrix.tocoo().data.tolist() == [True, True]


def test_mtx_cli_roundtrip_preserves_pattern_and_structure(tmp_path):
    source = tmp_path / "source.mtx"
    source.write_text(
        "\n".join(
            [
                "%%MatrixMarket matrix coordinate pattern symmetric",
                "% sample",
                "3 3 2",
                "2 1",
                "3 3",
            ]
        )
    )

    binsparse_path = tmp_path / "matrix.bsp.h5"
    regenerated = tmp_path / "regenerated.mtx"

    assert _cli.mtx2bsp_main([str(source), str(binsparse_path)]) == 0
    assert _cli.bsp2mtx_main([str(binsparse_path), str(regenerated)]) == 0
    regenerated_payload = read_matrix_market(regenerated)

    with h5py.File(binsparse_path, "r") as handle:
        metadata = read_attr(handle, "binsparse")["binsparse"]

    assert metadata["format"] == "COO"
    assert metadata["structure"] == "symmetric_lower"
    assert metadata["data_types"]["values"] == "iso[bint8]"
    assert regenerated_payload.is_iso is True
    assert regenerated_payload.structure == "symmetric_lower"
    assert regenerated.read_text().splitlines()[0] == "%%MatrixMarket matrix coordinate pattern symmetric"


def test_check_equivalence_understands_hdf5_group_paths(tmp_path):
    matrix = sparse.coo_matrix(([True, True], ([1, 2], [0, 2])), shape=(3, 3))
    path = tmp_path / "grouped.h5"
    binsparse.write_hdf5(
        path,
        matrix,
        dataset="nested",
        format_name="COO",
        structure="symmetric_lower",
        is_iso=True,
    )

    source = tmp_path / "source.mtx"
    source.write_text(
        "\n".join(
            [
                "%%MatrixMarket matrix coordinate pattern symmetric",
                "3 3 2",
                "2 1",
                "3 3",
            ]
        )
    )

    result = _cli.check_equivalence_main([str(source), f"{path}:nested"])
    assert result == 0
