import pytest
from split_bill import split_bill


def test_shares_add_up():
    assert split_bill(100, 3) == [34, 33, 33]


def test_zero_people_is_rejected():
    with pytest.raises(ValueError):
        split_bill(100, 0)


def test_negative_people_is_rejected():
    with pytest.raises(ValueError):
        split_bill(100, -2)
