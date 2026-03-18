from importlib.metadata import version

from binsparse._io.api import read, read_hdf5, write, write_hdf5

__version__ = version("binsparse")
del version
