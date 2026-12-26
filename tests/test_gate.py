"""who the ai service talks to. it learns from what it is sent, so this decides who can teach it."""

import pytest
from fastapi.testclient import TestClient

import gate
from api_server import create_app

TOKEN = "0123456789abcdef"
HERE = {"base_url": "http://localhost:5001", "client": ("127.0.0.1", 40000)}
PATHS = [("POST", "/analyze"), ("GET", "/model/status"), ("POST", "/model/audit"), ("GET", "/docs"), ("GET", "/openapi.json")]


@pytest.fixture(scope="module")
def without(tmp_path_factory):
    return create_app(str(tmp_path_factory.mktemp("state")), token="")


@pytest.fixture(scope="module")
def with_token(tmp_path_factory):
    return create_app(str(tmp_path_factory.mktemp("state")), token=TOKEN)


@pytest.mark.parametrize("method, path", PATHS)
def test_with_a_token_nothing_but_health_is_open(with_token, method, path):
    client = TestClient(with_token, base_url="http://ai:5001", client=("172.18.0.7", 40000))
    for sent in (None, "", "Bearer", f"Bearer {TOKEN}x", f"Bearer {TOKEN[:-1]}", TOKEN, "Bearer é"):
        headers = {} if sent is None else {"authorization": sent.encode("latin-1")}
        assert client.request(method, path, headers=headers).status_code == 401, sent
    assert client.request(method, path, headers={"authorization": f"Bearer {TOKEN}"}).status_code in (200, 422)
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize("method, path", PATHS)
def test_without_one_only_this_machine_is_answered(without, method, path):
    assert TestClient(without, **HERE).request(method, path).status_code in (200, 422)
    for address in ("::1", "::ffff:127.0.0.1"):
        assert TestClient(without, base_url="http://[::1]:5001", client=(address, 1)).request(method, path).status_code != 403
    other_machine = TestClient(without, base_url="http://localhost:5001", client=("192.168.1.9", 40000))
    assert other_machine.request(method, path).status_code == 403


def test_a_web_page_cannot_teach_the_model(without):
    # a page on another site can make a browser on this machine send this
    page = TestClient(without, **HERE).post("/analyze", json={}, headers={"origin": "https://evil.example"})
    assert page.status_code == 403 and "AEGORIA_SERVICE_TOKEN" in page.json()["detail"]
    # and one that points its own name at this machine could read the answer
    renamed = TestClient(without, base_url="http://evil.example:5001", client=("127.0.0.1", 40000))
    assert renamed.get("/model/status").status_code == 403


def test_a_short_token_stops_the_start(tmp_path):
    with pytest.raises(SystemExit, match="too short"):
        create_app(str(tmp_path), token="secret")


@pytest.mark.parametrize("chunked", [True, False])
def test_bodies_are_limited_while_they_arrive(without, monkeypatch, chunked):
    monkeypatch.setattr(gate, "MAX_BODY", 1000)
    body = b"{" + b" " * 2000 + b"}"
    content = (body[i:i + 100] for i in range(0, len(body), 100)) if chunked else body
    answer = TestClient(without, **HERE).post("/analyze", content=content)
    assert answer.status_code == 413, answer.text
