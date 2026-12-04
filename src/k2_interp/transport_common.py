"""Same-origin, idempotent result polling for long Modal web-function calls."""

from __future__ import annotations

import time
from urllib.parse import urljoin, urlsplit

REDIRECTS = {301, 302, 303, 307, 308}


def post_with_result_poll(client, base_url, headers, payload, *, max_polls=120, sleep=time.sleep):
    """POST once, then retry only same-origin result-poll GETs, never the generation."""
    response = client.post(base_url + "/v1/chat/completions", headers=headers, json=payload)
    destination = None
    redirects = 0
    for poll in range(max_polls):
        if response.status_code in REDIRECTS:
            destination = urljoin(base_url, response.headers["location"])
            if urlsplit(destination).netloc != urlsplit(base_url).netloc:
                raise RuntimeError("Refusing a cross-origin generation redirect")
            redirects += 1
        elif response.status_code == 408 and destination is not None:
            sleep(min(5.0, 0.5 * (2 ** min(poll, 4))))
        else:
            break
        response = client.get(destination, headers=headers)
    else:
        raise RuntimeError(f"Result polling exceeded {max_polls} attempts")
    if response.status_code >= 400:
        raise RuntimeError(
            f"Endpoint returned HTTP {response.status_code}; response body retained remotely"
        )
    return response, redirects
