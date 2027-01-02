"""Shared retry budget for public CSV and JSON readers."""
import time
from typing import Optional

import requests

from data_definitions import API_TIMEOUT


def get_with_retries(
    url: str,
    *,
    params: Optional[dict] = None,
    headers: Optional[dict] = None,
    transient_statuses=frozenset({429}),
    timeout: float = API_TIMEOUT,
    max_attempts: int = 3,
    initial_backoff_seconds: float = 1.0,
) -> requests.Response:
    """GET a URL with exponential backoff on connection errors, 429s, and 5xx statuses."""
    if max_attempts < 1:
        raise ValueError("At least one HTTP attempt is required")
    options = {"timeout": timeout}
    if params is not None:
        options["params"] = params
    if headers is not None:
        options["headers"] = headers
    response = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.get(url, **options)
        except requests.RequestException:
            if attempt >= max_attempts:
                raise
            time.sleep(initial_backoff_seconds * (2 ** (attempt - 1)))
            continue

        transient = response.status_code in transient_statuses or 500 <= response.status_code <= 599
        if transient and attempt < max_attempts:
            time.sleep(initial_backoff_seconds * (2 ** (attempt - 1)))
            continue
        break

    assert response is not None
    response.raise_for_status()
    return response
