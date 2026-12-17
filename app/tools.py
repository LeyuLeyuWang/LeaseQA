import re
from datetime import date, timedelta
from decimal import Decimal, localcontext
from typing import Annotated

from pydantic import Field, StrictInt


def add_calendar_days(
    start_date: str, days: Annotated[StrictInt, Field(ge=0, le=3650)],
) -> dict[str, str]:
    """Add ordinary calendar days to an ISO date (YYYY-MM-DD)."""
    if not isinstance(start_date, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", start_date):
        raise ValueError("start_date must be YYYY-MM-DD.")
    if type(days) is not int or not 0 <= days <= 3650:
        raise ValueError("days must be an integer from 0 to 3650.")
    try:
        return {"date": (date.fromisoformat(start_date) + timedelta(days=days)).isoformat()}
    except (ValueError, OverflowError):
        raise ValueError("Use a valid start date and a representable result date.") from None


def calculate_total_cost(amounts: list[str]) -> dict[str, str]:
    """Sum 1 to 20 nonnegative USD decimal strings with up to two decimal places."""
    if not isinstance(amounts, list) or not 1 <= len(amounts) <= 20 or any(
        not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,100}(?:\.[0-9]{1,2})?", value)
        for value in amounts
    ):
        raise ValueError("Use 1 to 20 nonnegative USD amount strings with up to two decimal places.")
    with localcontext() as context:
        context.prec = 105
        total = sum(Decimal(value) for value in amounts)
    return {"currency": "USD", "total": f"{total:.2f}"}

