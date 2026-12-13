from fastapi.testclient import TestClient

from app.api import app, get_pipeline


def make_client(pipeline):
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    return TestClient(app)


def test_health():
    assert TestClient(app).get("/health").json() == {"status": "ok"}


def test_ask_returns_answer_with_sources(make_pipeline):
    client = make_client(make_pipeline(responses=["The ICU limit is PKR 40,000 per day [1]."]))
    response = client.post("/ask", json={"question": "What is the ICU limit per day?"})
    assert response.status_code == 200
    body = response.json()
    assert "40,000" in body["answer"]
    assert body["sources"][0]["source"] == "health_policy.md"
    app.dependency_overrides.clear()


def test_ask_rejects_empty_question(make_pipeline):
    client = make_client(make_pipeline(responses=[]))
    assert client.post("/ask", json={"question": ""}).status_code == 422
    app.dependency_overrides.clear()
