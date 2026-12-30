"""Read tensors from a PyTorch .pth zip without PyTorch, allowing only tensor-building globals."""
import collections
import pickle
import zipfile

import numpy as np

DTYPES = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64,
          "LongStorage": np.int64, "IntStorage": np.int32, "BoolStorage": np.bool_, "ByteStorage": np.uint8}


class _Opaque:
    """Stands in for config objects we do not need. Never runs their code."""
    def __init__(self, *a, **k): pass
    def __setstate__(self, s): pass
    def __setitem__(self, k, v): pass
    def append(self, v): pass
    def extend(self, v): pass


def _rebuild(storage, offset, size, stride, *_):
    a = storage[offset:]
    return np.lib.stride_tricks.as_strided(a, size, [s * a.itemsize for s in stride]).copy() if size else a[:1].reshape(())


def load_pth(path):
    with zipfile.ZipFile(path) as z:
        pkl = next(n for n in z.namelist() if n.endswith("data.pkl"))
        root = pkl[:-len("data.pkl")]

        class U(pickle.Unpickler):
            def find_class(self, module, name):
                if name in DTYPES:
                    return DTYPES[name]
                if name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                    return _rebuild
                if name == "_rebuild_parameter":
                    return lambda data, *a: data
                if (module, name) == ("collections", "OrderedDict"):
                    return collections.OrderedDict
                return _Opaque

            def persistent_load(self, pid):
                _, dtype, key, _, n = pid
                return np.frombuffer(z.read(f"{root}data/{key}"), dtype=dtype, count=n)

        with z.open(pkl) as f:
            return U(f).load()
