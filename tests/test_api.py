from fastapi.testclient import TestClient
from lineslm import LM
from lineslm.api import create_app

def test_openai_style_contract():
    client = TestClient(create_app(LM(d=16, h=2, n=1, c=32)))
    assert client.get("/v1/models").json()["data"][0]["id"] == "25lineslm-geo"
    body = {"model": "25lineslm-geo", "messages": [{"role": "user", "content": "Capital?"}], "temperature": 0, "max_tokens": 2}
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    assert isinstance(response.json()["choices"][0]["message"]["content"], str)
    assert client.post("/v1/chat/completions", json={**body, "stream": True}).status_code == 422
    assert client.post("/v1/chat/completions", json={**body, "model": "unknown"}).status_code == 404
