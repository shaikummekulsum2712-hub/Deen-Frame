# WHAT: Automatic tests for the health check, project CRUD and OutputSpec rules.
# WHY:  Tests prove the foundation works and catch breakage when we change things later.
#       They use an in-memory SQLite database, so no Docker or PostgreSQL is needed.
# HOW:  We swap the real get_db for one that uses SQLite (dependency_overrides), then
#       call the API with FastAPI's TestClient. Run with:  pytest   (inside backend/)

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app


@pytest.fixture()
def client():
    # StaticPool keeps one in-memory database alive for the whole test
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, expire_on_commit=False)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    yield TestClient(app)
    app.dependency_overrides.clear()


def make_project(client, domain="islamic"):
    return client.post("/api/projects", json={"title": "Test", "domain": domain}).json()


def test_create_and_get_project(client):
    created = client.post("/api/projects", json={"title": "My first video", "domain": "islamic"})
    assert created.status_code == 201
    body = created.json()
    assert body["status"] == "CREATED"
    assert body["output_spec"] is None
    fetched = client.get(f"/api/projects/{body['id']}")
    assert fetched.json()["title"] == "My first video"


def test_list_projects_newest_first(client):
    make_project(client)
    second = client.post("/api/projects", json={"title": "Second", "domain": "islamic"}).json()
    ids = [p["id"] for p in client.get("/api/projects").json()]
    assert ids[0] == second["id"]


def test_invalid_domain_rejected(client):
    r = client.post("/api/projects", json={"title": "x", "domain": "cooking"})
    assert r.status_code == 422


def test_empty_title_rejected(client):
    r = client.post("/api/projects", json={"title": "", "domain": "islamic"})
    assert r.status_code == 422


def test_missing_project_is_404(client):
    assert client.get("/api/projects/999").status_code == 404


def test_update_and_delete(client):
    p = make_project(client)
    r = client.patch(f"/api/projects/{p['id']}", json={"title": "Renamed", "status": "MEDIA_READY"})
    assert r.json()["title"] == "Renamed"
    assert r.json()["status"] == "MEDIA_READY"
    assert client.delete(f"/api/projects/{p['id']}").status_code == 204
    assert client.get(f"/api/projects/{p['id']}").status_code == 404


def test_save_output_spec_adds_safety_constraint(client):
    p = make_project(client)
    spec = {"domain": "islamic", "output_type": "educational_explanation"}
    r = client.put(f"/api/projects/{p['id']}/output-spec", json=spec)
    assert r.status_code == 200
    body = r.json()
    assert body["output_type"] == "educational_explanation"
    assert "no_depiction_of_prophets_or_companions" in body["output_spec"]["content_constraints"]


def test_islamic_response_cannot_skip_research(client):
    p = make_project(client)
    spec = {"domain": "islamic", "output_type": "respectful_rebuttal", "research_required": False}
    assert client.put(f"/api/projects/{p['id']}/output-spec", json=spec).status_code == 422


def test_islamic_summary_can_skip_research(client):
    p = make_project(client)
    spec = {"domain": "islamic", "output_type": "summary", "research_required": False}
    assert client.put(f"/api/projects/{p['id']}/output-spec", json=spec).status_code == 200


def test_output_spec_domain_must_match_project(client):
    p = make_project(client, domain="islamic")
    spec = {"domain": "general_education", "output_type": "summary"}
    assert client.put(f"/api/projects/{p['id']}/output-spec", json=spec).status_code == 422


def test_duration_limits(client):
    p = make_project(client)
    spec = {"domain": "islamic", "output_type": "summary", "target_duration_seconds": 5}
    assert client.put(f"/api/projects/{p['id']}/output-spec", json=spec).status_code == 422


def test_health_endpoint_responds(client):
    # in the test setup the real database is not running, so health reports it honestly
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] in ("ok", "degraded")
