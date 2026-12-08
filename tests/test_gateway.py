import pytest
from fastapi.testclient import TestClient

from app import main
from app.model import get_model

KEY = "test-key-not-a-real-secret"


class FakeModel:
    name = "fake"

    def generate(self, prompt, max_new_tokens):
        return "hello"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("GATEWAY_API_KEY", KEY)
    monkeypatch.setattr(main, "limiter", main.RateLimiter(max_requests=2))
    main.app.dependency_overrides[get_model] = FakeModel
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def ask(client, key=KEY, prompt="Hi"):
    return client.post("/v1/generate", json={"prompt": prompt}, headers={"X-API-Key": key})


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_correct_key_gets_an_answer(client):
    response = ask(client)
    assert response.status_code == 200
    assert response.json()["answer"] == "hello"


def test_wrong_key_is_rejected(client):
    assert ask(client, key="wrong").status_code == 401


def test_no_configured_key_closes_the_gateway(client, monkeypatch):
    monkeypatch.delenv("GATEWAY_API_KEY")
    assert ask(client).status_code == 503


def test_rate_limit(client):
    assert [ask(client).status_code for _ in range(3)] == [200, 200, 429]


def test_too_long_prompt_is_rejected(client):
    assert ask(client, prompt="x" * 2001).status_code == 422
