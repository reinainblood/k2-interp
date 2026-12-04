import pytest

from k2_interp.transport_common import post_with_result_poll


class Response:
    def __init__(self, status, location=None):
        self.status_code = status
        self.headers = {"location": location} if location else {}


class Client:
    def __init__(self):
        self.posts = 0
        self.gets = 0
        self.calls = []

    def post(self, *_args, **_kwargs):
        self.posts += 1
        self.calls.append("post")
        return Response(303, "/poll")

    def get(self, *_args, **_kwargs):
        self.gets += 1
        self.calls.append("get")
        return Response(408) if self.gets < 3 else Response(200)


def test_result_poll_retries_get_without_resubmitting_generation():
    client = Client()
    response, redirects = post_with_result_poll(
        client, "https://example.modal.run", {}, {}, sleep=lambda _: None
    )
    assert response.status_code == 200
    assert redirects == 1
    assert client.posts == 1
    assert client.gets == 3
    assert client.calls == ["post", "get", "get", "get"]


def test_initial_timeout_does_not_retry_generation():
    class TimeoutClient(Client):
        def post(self, *_args, **_kwargs):
            self.posts += 1
            return Response(408)

    client = TimeoutClient()
    with pytest.raises(RuntimeError, match="HTTP 408"):
        post_with_result_poll(client, "https://example.modal.run", {}, {}, sleep=lambda _: None)
    assert client.posts == 1
    assert client.gets == 0
