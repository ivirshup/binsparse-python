# binsparse

[![Tests][badge-tests]][link-tests]
[![Documentation][badge-docs]][link-docs]

[badge-tests]: https://img.shields.io/github/actions/workflow/status/ivirshup/binsparse-python/test.yaml?branch=main
[link-tests]: https://github.com/ivirshup/binsparse-python/actions/workflows/test.yml
[badge-docs]: https://img.shields.io/readthedocs/binsparse-python

[binsparse](https://github.com/graphblas/binsparse-specification) implementation in python.

## Getting started

Please refer to the [documentation][link-docs]. In particular, the

-   [API documentation][link-api].

## Installation

You need to have Python 3.9 or newer installed on your system. If you don't have
Python installed, we recommend installing [Mambaforge](https://github.com/conda-forge/miniforge#mambaforge).

To install binsparse:

<!--
1) Install the latest release of `binsparse` from `PyPI <https://pypi.org/project/binsparse/>`_:

```bash
pip install binsparse-python
```
-->

1. Install the latest development version:

```bash
pip install git+https://github.com/ivirshup/binsparse-python.git@main
```

## CLI

The development branch exposes the interoperability binaries used by
`binsparse-tests`:

- `mtx2bsp`
- `bsp2mtx`
- `check_equivalence`
- `check_canonical_equivalence`
- `canonical2bsp`

## Release notes

See the [changelog][changelog].

## Contact

If you found a bug, please use the [issue tracker][issue-tracker].

## Citation

> t.b.a

[scverse-discourse]: https://discourse.scverse.org/
[issue-tracker]: https://github.com/ivirshup/binsparse-python/issues
[changelog]: https://binsparse-python.readthedocs.io/latest/changelog.html
[link-docs]: https://binsparse-python.readthedocs.io
[link-api]: https://binsparse-python.readthedocs.io/latest/api.html
