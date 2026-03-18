from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
from scipy import sparse

from binsparse._core import (
    SPEC_VERSION,
    SparseMatrixPayload,
    attach_metadata,
    canonicalize_coo,
    convert_to_format,
    normalize_format,
    normalize_structure,
)
from binsparse._io.utils import read_attr, write_attrs

_DTYPE_STR_REGISTRY = {
    np.dtype("int8"): "int8",
    np.dtype("int16"): "int16",
    np.dtype("int32"): "int32",
    np.dtype("int64"): "int64",
    np.dtype("uint8"): "uint8",
    np.dtype("uint16"): "uint16",
    np.dtype("uint32"): "uint32",
    np.dtype("uint64"): "uint64",
    np.dtype("float32"): "float32",
    np.dtype("float64"): "float64",
    np.dtype("bool"): "bint8",
}
_DTYPE_FROM_STR = {value: key for key, value in _DTYPE_STR_REGISTRY.items() if value != "bint8"}
_DTYPE_FROM_STR["bint8"] = np.dtype("bool")


def dtype_str(x: np.dtype) -> str:
    dtype = np.dtype(x)
    result = _DTYPE_STR_REGISTRY.get(dtype)
    if result is not None:
        return result

    if dtype == np.dtype("complex64"):
        return "complex[float32]"
    if dtype == np.dtype("complex128"):
        return "complex[float64]"

    raise ValueError(f"unrecognized dtype: {x}")


def _decode_type(type_name: str) -> tuple[np.dtype, bool, bool]:
    is_iso = False
    is_complex = False
    current = type_name

    while True:
        if current.startswith("iso[") and current.endswith("]"):
            is_iso = True
            current = current[4:-1]
            continue
        if current.startswith("complex[") and current.endswith("]"):
            is_complex = True
            current = current[8:-1]
            continue
        break

    base_dtype = _DTYPE_FROM_STR.get(current)
    if base_dtype is None:
        raise ValueError(f"unsupported binsparse dtype: {type_name}")
    return base_dtype, is_iso, is_complex


def _read_descriptor(group) -> tuple[dict[str, object], dict[str, object]]:
    document = read_attr(group, "binsparse")
    if not isinstance(document, Mapping):
        raise TypeError("binsparse attribute must be a mapping")

    if "binsparse" in document:
        descriptor = document["binsparse"]
        if not isinstance(descriptor, Mapping):
            raise TypeError("nested binsparse descriptor must be a mapping")
        user_attributes = {key: value for key, value in document.items() if key != "binsparse"}
        return dict(descriptor), user_attributes

    return dict(document), {}


def _values_from_dataset(dataset, type_name: str, nnz: int) -> np.ndarray:
    base_dtype, is_iso, is_complex = _decode_type(type_name)
    values = np.asarray(dataset[()])

    if is_complex:
        values = np.asarray(values, dtype=base_dtype)
        values = values.reshape(-1, 2)
        values = values[:, 0] + 1j * values[:, 1]
    else:
        values = np.asarray(values, dtype=base_dtype)

    if is_iso:
        if nnz == 0:
            return np.asarray([], dtype=values.dtype)
        if values.size == 0:
            raise ValueError("ISO values must store exactly one value")
        return np.repeat(values[:1], nnz)

    if values.size != nnz:
        raise ValueError(f"expected {nnz} stored values, found {values.size}")
    return values


def _build_dcsr_matrix(group, descriptor: Mapping[str, object], values: np.ndarray) -> sparse.csr_matrix:
    shape = tuple(descriptor["shape"])
    rows = np.asarray(group["indices_0"][()])
    indices = np.asarray(group["indices_1"][()])
    compressed_indptr = np.asarray(group["pointers_to_1"][()])

    indptr = np.zeros(shape[0] + 1, dtype=compressed_indptr.dtype)
    prev_row = -1
    for row, start in zip(rows, compressed_indptr[:-1], strict=True):
        indptr[prev_row + 1 : int(row) + 1] = start
        prev_row = int(row)
    indptr[prev_row + 1 :] = compressed_indptr[-1]

    return sparse.csr_matrix((values, indices, indptr), shape=shape)


def _build_dcsc_matrix(group, descriptor: Mapping[str, object], values: np.ndarray) -> sparse.csc_matrix:
    shape = tuple(descriptor["shape"])
    columns = np.asarray(group["indices_0"][()])
    indices = np.asarray(group["indices_1"][()])
    compressed_indptr = np.asarray(group["pointers_to_1"][()])

    indptr = np.zeros(shape[1] + 1, dtype=compressed_indptr.dtype)
    prev_column = -1
    for column, start in zip(columns, compressed_indptr[:-1], strict=True):
        indptr[prev_column + 1 : int(column) + 1] = start
        prev_column = int(column)
    indptr[prev_column + 1 :] = compressed_indptr[-1]

    return sparse.csc_matrix((values, indices, indptr), shape=shape)


def read_payload(group) -> SparseMatrixPayload:
    descriptor, user_attributes = _read_descriptor(group)
    format_name = str(descriptor["format"]).upper()
    normalized_format = normalize_format(format_name)
    shape = tuple(descriptor["shape"])
    nnz = int(descriptor.get("number_of_stored_values", 0))
    structure = normalize_structure(descriptor.get("structure"))
    data_types = descriptor["data_types"]

    values = _values_from_dataset(group["values"], data_types["values"], nnz)
    _, is_iso, _ = _decode_type(data_types["values"])

    if normalized_format == "CSR":
        matrix = sparse.csr_matrix(
            (
                values,
                np.asarray(group["indices_1"][()]),
                np.asarray(group["pointers_to_1"][()]),
            ),
            shape=shape,
        )
    elif normalized_format == "CSC":
        matrix = sparse.csc_matrix(
            (
                values,
                np.asarray(group["indices_1"][()]),
                np.asarray(group["pointers_to_1"][()]),
            ),
            shape=shape,
        )
    elif normalized_format == "COO":
        matrix = sparse.coo_matrix(
            (
                values,
                (
                    np.asarray(group["indices_0"][()]),
                    np.asarray(group["indices_1"][()]),
                ),
            ),
            shape=shape,
        )
    elif normalized_format == "DCSR":
        matrix = _build_dcsr_matrix(group, descriptor, values)
    elif normalized_format == "DCSC":
        matrix = _build_dcsc_matrix(group, descriptor, values)
    else:
        raise NotImplementedError(f"no implementation for format {format_name}")

    return SparseMatrixPayload(
        matrix=attach_metadata(matrix, SparseMatrixPayload(
            matrix=matrix,
            format=format_name,
            structure=structure,
            is_iso=is_iso,
            version=str(descriptor.get("version", SPEC_VERSION)),
            field=None,
            user_attributes=user_attributes,
        )),
        format=format_name,
        structure=structure,
        is_iso=is_iso,
        version=str(descriptor.get("version", SPEC_VERSION)),
        field=None,
        user_attributes=user_attributes,
    )


def _descriptor_for_matrix(
    matrix: sparse.spmatrix,
    format_name: str,
    *,
    structure: str | None,
    is_iso: bool,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    converted = convert_to_format(matrix, format_name)
    normalized_format = normalize_format(format_name)
    arrays: dict[str, np.ndarray] = {}

    if normalized_format == "CSR":
        assert isinstance(converted, sparse.csr_matrix)
        arrays["pointers_to_1"] = np.asarray(converted.indptr)
        arrays["indices_1"] = np.asarray(converted.indices)
        values = np.asarray(converted.data)
    elif normalized_format == "CSC":
        assert isinstance(converted, sparse.csc_matrix)
        arrays["pointers_to_1"] = np.asarray(converted.indptr)
        arrays["indices_1"] = np.asarray(converted.indices)
        values = np.asarray(converted.data)
    elif normalized_format == "COO":
        coo = canonicalize_coo(converted)
        arrays["indices_0"] = np.asarray(coo.row)
        arrays["indices_1"] = np.asarray(coo.col)
        values = np.asarray(coo.data)
    else:
        raise NotImplementedError(f"unsupported write format: {format_name}")

    if values.size == 0:
        is_iso = False

    values_type = dtype_str(values.dtype)
    if is_iso:
        values_type = f"iso[{values_type}]"

    data_types = {name: dtype_str(array.dtype) for name, array in arrays.items()}
    data_types["values"] = values_type

    descriptor = {
        "version": SPEC_VERSION,
        "format": normalized_format,
        "shape": list(converted.shape),
        "number_of_stored_values": int(converted.nnz),
        "data_types": data_types,
    }
    if structure is not None:
        descriptor["structure"] = structure

    if is_iso and values.size > 0:
        arrays["values"] = values[:1]
    else:
        arrays["values"] = values

    return descriptor, arrays


def _on_disk_array(name: str, array: np.ndarray, type_name: str) -> np.ndarray:
    _, _, is_complex = _decode_type(type_name)
    result = np.asarray(array)

    if type_name.endswith("bint8]") or type_name == "bint8":
        return result.astype(np.int8, copy=False)
    if is_complex:
        base_dtype, _, _ = _decode_type(type_name)
        return np.column_stack((result.real, result.imag)).reshape(-1).astype(base_dtype, copy=False)
    return result


def _replace_dataset(group, name: str, data: np.ndarray, dataset_kwargs: Mapping) -> None:
    if name in group:
        del group[name]
    if hasattr(group, "create_array"):
        group.create_array(name, data=data, **dataset_kwargs)
    else:
        group.create_dataset(name, data=data, **dataset_kwargs)


def write_group(
    group,
    matrix: sparse.spmatrix,
    *,
    format_name: str,
    structure: str | None = None,
    is_iso: bool = False,
    user_attributes: Mapping[str, object] = MappingProxyType({}),
    dataset_kwargs: Mapping = MappingProxyType({}),
) -> None:
    normalized_structure = normalize_structure(structure)
    descriptor, arrays = _descriptor_for_matrix(
        matrix,
        format_name,
        structure=normalized_structure,
        is_iso=is_iso,
    )
    document = {"binsparse": descriptor, **dict(user_attributes)}
    write_attrs(group, "binsparse", document)

    for name, array in arrays.items():
        on_disk = _on_disk_array(name, array, descriptor["data_types"][name])
        _replace_dataset(group, name, on_disk, dataset_kwargs)


def read_csr(group) -> sparse.csr_matrix:
    payload = read_payload(group)
    if normalize_format(payload.format) != "CSR":
        raise AssertionError("expected CSR payload")
    return payload.matrix


def read_csc(group) -> sparse.csc_matrix:
    payload = read_payload(group)
    if normalize_format(payload.format) != "CSC":
        raise AssertionError("expected CSC payload")
    return payload.matrix


def read_coo(group) -> sparse.coo_matrix:
    payload = read_payload(group)
    if normalize_format(payload.format) != "COO":
        raise AssertionError("expected COO payload")
    return canonicalize_coo(payload.matrix)


def write_csr(
    store,
    key: str,
    x: sparse.csr_matrix,
    *,
    structure: str | None = None,
    is_iso: bool = False,
    user_attributes: Mapping[str, object] = MappingProxyType({}),
    dataset_kwargs: Mapping = MappingProxyType({}),
) -> None:
    group = store.require_group(key)
    write_group(
        group,
        x,
        format_name="CSR",
        structure=structure,
        is_iso=is_iso,
        user_attributes=user_attributes,
        dataset_kwargs=dataset_kwargs,
    )


def write_csc(
    store,
    key: str,
    x: sparse.csc_matrix,
    *,
    structure: str | None = None,
    is_iso: bool = False,
    user_attributes: Mapping[str, object] = MappingProxyType({}),
    dataset_kwargs: Mapping = MappingProxyType({}),
) -> None:
    group = store.require_group(key)
    write_group(
        group,
        x,
        format_name="CSC",
        structure=structure,
        is_iso=is_iso,
        user_attributes=user_attributes,
        dataset_kwargs=dataset_kwargs,
    )


def write_coo(
    store,
    key: str,
    x: sparse.coo_matrix,
    *,
    structure: str | None = None,
    is_iso: bool = False,
    user_attributes: Mapping[str, object] = MappingProxyType({}),
    dataset_kwargs: Mapping = MappingProxyType({}),
) -> None:
    group = store.require_group(key)
    write_group(
        group,
        x,
        format_name="COO",
        structure=structure,
        is_iso=is_iso,
        user_attributes=user_attributes,
        dataset_kwargs=dataset_kwargs,
    )
