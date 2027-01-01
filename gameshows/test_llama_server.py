import json

import pytest
import requests

from . import dialogue as d, llama_server as api


@pytest.fixture
def backend(monkeypatch, tmp_path):
    monkeypatch.setenv("SI_LLAMA_PORT", "18789")
    monkeypatch.setenv("SI_MODEL", str(tmp_path / "missing.gguf"))
    d.server.cache_clear()
    instance = d.server(18789)
    calls = []

    def send(method, url, **kwargs):
        assert not kwargs["allow_redirects"]
        assert not instance.session.trust_env
        assert url.startswith("http://127.0.0.1:18789/")
        calls.append((method, url, kwargs))
        body = (
            {"data": [{"id": api.ALIAS}]}
            if method == "GET"
            else {"content": '{"candidates":["Москва"]}'}
        )
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(body).encode()
        return response

    monkeypatch.setattr(instance.session, "request", send)
    yield calls
    d.server.cache_clear()


def ask(work, refresh=False):
    return d.infer(work, "Тест", {"q": "Столица?"}, d.Guesses, refresh).candidates


def test_remote_schema_cache_and_refresh(tmp_path, backend):
    assert ask(tmp_path) == ["Москва"]
    assert ask(tmp_path) == ["Москва"]
    assert len(backend) == 2
    method, url, args = backend[1]
    assert method == "POST" and url.endswith("/completion")
    body = args["json"]
    assert body["json_schema"] == d.Guesses.model_json_schema()
    assert "Столица?" in body["prompt"] and "<think>" in body["prompt"]
    assert ask(tmp_path, True) == ["Москва"]
    assert len(backend) == 3


def test_unavailable_server_uses_existing_cpu_cache(tmp_path, backend, monkeypatch):
    d.model_path().touch()
    assert ask(tmp_path) == ["Москва"]
    monkeypatch.delenv("SI_LLAMA_PORT")

    def no_cpu(*args):
        raise RuntimeError("CPU")

    monkeypatch.setattr(d, "engine", no_cpu)
    with pytest.raises(RuntimeError, match="CPU"):
        ask(tmp_path)
    remote = next((tmp_path / "dialogue-cache").glob("*.json"))
    prompt = backend[1][2]["json"]["prompt"]
    local = d.cache_path(
        tmp_path, d.identify(d.model_path()), prompt, d.Guesses.model_json_schema()
    )
    assert remote != local
    local.write_text('{"candidates":["Казань"]}')
    monkeypatch.setenv("SI_LLAMA_PORT", "18789")
    monkeypatch.setattr(api, "ALIAS", "another-model")
    instance = d.server(18789)
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(instance.session, "request", fail)
    assert ask(tmp_path) == ask(tmp_path) == ["Казань"]
    assert len(calls) == 1
    assert len(list(local.parent.glob("*.json"))) == 2


def test_wrong_model_rejected_before_prompt(tmp_path, backend, monkeypatch):
    instance = d.server(18789)
    response = requests.Response()
    response.status_code = 200
    response._content = b'{"data":[{"id":"other"}]}'
    monkeypatch.setattr(instance.session, "get", lambda *args, **kwargs: response)
    with pytest.raises(RuntimeError, match="Ожидалась модель"):
        ask(tmp_path)
    assert not backend


def test_benchmark_rechecks_alias_before_every_request(backend, monkeypatch):
    client = api.Server(18789, expected=api.ALIAS_14B)
    monkeypatch.setattr(client.session, "request", d.server(18789).session.request)
    monkeypatch.setattr(api, "ALIAS", api.ALIAS_14B)
    client.complete("first", {})
    monkeypatch.setattr(api, "ALIAS", "different")
    with pytest.raises(RuntimeError, match="Ожидалась модель"):
        client.complete("second", {})
    assert [method for method, *_ in backend] == ["GET", "POST", "GET"]


def test_invalid_port(monkeypatch):
    monkeypatch.setenv("SI_LLAMA_PORT", "8080@example.com")
    with pytest.raises(ValueError, match="SI_LLAMA_PORT"):
        api.port()
