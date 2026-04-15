from __future__ import annotations

import json
from collections.abc import Mapping

from binsparse._types import H5Array, H5Group


def _is_h5_element(element) -> bool:
    return isinstance(element, H5Array | H5Group)


def write_attrs(element, key: str, value) -> None:
    if not hasattr(element, "attrs"):
        raise NotImplementedError(f"no implementation for type {type(element)}")

    if _is_h5_element(element):
        element.attrs[key] = json.dumps(value)
    else:
        element.attrs[key] = value


def read_attr(element, key: str):
    if not hasattr(element, "attrs"):
        raise NotImplementedError(f"no implementation for type {type(element)}")

    value = element.attrs[key]
    if _is_h5_element(element):
        if isinstance(value, bytes):
            value = value.decode()
        return json.loads(value)
    if isinstance(value, Mapping):
        return dict(value)
    return value
