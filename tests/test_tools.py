import pytest

from app.tools import add_calendar_days, calculate_total_cost


def test_calendar_days_and_exact_amounts():
    assert add_calendar_days("2026-12-20", 30) == {"date": "2027-01-19"}
    assert add_calendar_days("2028-02-29", 0) == {"date": "2028-02-29"}
    assert calculate_total_cost(["900", "900"]) == {"currency": "USD", "total": "1800.00"}
    assert calculate_total_cost(["0.10", "0.20"])["total"] == "0.30"


@pytest.mark.parametrize("start,days", [
    ("20261220", 30), ("2026-02-29", 1), ("9999-12-31", 1), ("2026-12-20", -1),
    ("2026-12-20", 3651), ("2026-12-20", True),
])
def test_bad_dates(start, days):
    with pytest.raises(ValueError):
        add_calendar_days(start, days)


@pytest.mark.parametrize("amounts", [
    ["NaN"], ["Infinity"], ["-1"], ["1.001"], ["1e2"], [1], [], ["1"] * 21, "123", None,
])
def test_bad_amounts(amounts):
    with pytest.raises(ValueError):
        calculate_total_cost(amounts)

