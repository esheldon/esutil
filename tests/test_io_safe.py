import os
import tempfile

import pytest

from esutil import io


def test_read_yaml_plain_roundtrip():
    with tempfile.TemporaryDirectory() as tdir:
        fname = os.path.join(tdir, 'conf.yaml')
        data = {'a': 1, 'b': [1.5, 'x'], 'c': {'d': None}}
        io.write(fname, data)
        assert io.read(fname) == data


def test_read_yaml_does_not_construct_python_objects():
    with tempfile.TemporaryDirectory() as tdir:
        fname = os.path.join(tdir, 'bad.yaml')
        marker = os.path.join(tdir, 'executed')
        with open(fname, 'w') as fobj:
            fobj.write(
                "!!python/object/apply:os.system ['touch %s']\n" % marker
            )

        with pytest.raises(Exception):
            io.read(fname)

        assert not os.path.exists(marker)


def test_read_pyobj_literal_roundtrip():
    with tempfile.TemporaryDirectory() as tdir:
        fname = os.path.join(tdir, 'obj.pyobj')
        data = {'a': 1, 'b': (2, 3.5), 'c': ['x', None, True]}
        io.write(fname, data, type='pyobj')
        assert io.read(fname, type='pyobj') == data


def test_read_pyobj_does_not_execute_code():
    with tempfile.TemporaryDirectory() as tdir:
        fname = os.path.join(tdir, 'bad.pyobj')
        marker = os.path.join(tdir, 'executed')
        with open(fname, 'w') as fobj:
            fobj.write("__import__('os').system('touch %s')\n" % marker)

        with pytest.raises(ValueError):
            io.read(fname, type='pyobj')

        assert not os.path.exists(marker)
