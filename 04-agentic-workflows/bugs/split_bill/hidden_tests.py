import pytest
from split_bill import split_bill


@pytest.mark.parametrize(
    ("total", "people"), [(0, 4), (1, 3), (200, 3), (999, 7), (10, 5), (5, 1)]
)
def test_shares_are_fair_and_complete(total, people):
    shares = split_bill(total, people)
    assert len(shares) == people
    assert sum(shares) == total
    assert max(shares) - min(shares) <= 1
    assert shares == sorted(shares, reverse=True)


def test_negative_people_is_rejected():
    with pytest.raises(ValueError):
        split_bill(100, -2)
