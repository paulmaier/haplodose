import numpy as np


def test_integer_division():
    assert 3 / 2 == 1.5
    assert 3 // 2 == 1


def test_view_changes_parent():
    x = np.arange(10)
    v = x[2:5]
    v[0] = 99
    assert x[2] == 99


def test_copy_does_not_change_parent():
    x = np.arange(10)
    c = x[2:5].copy()
    c[0] = 99
    assert x[2] == 2


def test_broadcasting_shape():
    a = np.arange(3).reshape(3, 1)
    b = np.arange(4).reshape(1, 4)
    assert (a + b).shape == (3, 4)
