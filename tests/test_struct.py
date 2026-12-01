import numpy as np

from pykroger.struct import Struct


def test_struct_fields_named_like_dict_methods():
    s = Struct(values=[1, 2], items=['a'], name='x')
    assert s.values == [1, 2] and s.items == ['a'] and s.name == 'x'
    assert sorted(dict.keys(s)) == ['items', 'name', 'values']
    t = Struct(a=1)
    assert callable(t.values) and list(t.values()) == [1]


def test_struct_copy_is_deep():
    s = Struct(a=np.zeros(3), b=Struct(c=[1]))
    t = s.copy()
    t.a[0] = 1
    t.b.c.append(2)
    assert s.a[0] == 0 and s.b.c == [1]
