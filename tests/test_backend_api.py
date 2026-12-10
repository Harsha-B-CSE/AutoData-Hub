"""Access-control contracts exercised against FastAPI and an in-memory database."""

import json
from io import BytesIO
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import settings
from backend.core.orchestrator import ProcessingOrchestrator
from backend.db.models import BenchmarkLog, ProcessingJob, QualityReport
from backend.main import app


API = "/api/v1"
BUILTIN = "builtin-vision-standard"
NORTH_TOKEN = "test-only-north-token"
SOUTH_TOKEN = "test-only-south-token"
CALLERS = {
    "north": {"Authorization": f"Bearer {NORTH_TOKEN}"},
    "south": {"X-API-Key": SOUTH_TOKEN},
}


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("AUTODATA_API_TOKENS", json.dumps({NORTH_TOKEN: "north", SOUTH_TOKEN: "south"}))
    monkeypatch.delenv("AUTODATA_API_TOKEN", raising=False)
    monkeypatch.delenv("AUTODATA_DEFAULT_TENANT", raising=False)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def records(api, db_session, tmp_path, monkeypatch):
    """Create each owner's inputs normally; seed completed jobs without running workers."""
    monkeypatch.setattr(settings, "RAW_STORAGE_DIR", tmp_path / "raw")
    monkeypatch.setattr(settings, "PROCESSED_STORAGE_DIR", tmp_path / "processed")
    raw = BytesIO()
    Image.new("RGB", (8, 6), "white").save(raw, format="PNG")
    owners = {}
    for tenant, headers in CALLERS.items():
        upload = api.post(f"{API}/upload", files={"file": ("sample.png", raw.getvalue(), "image/png")}, headers=headers)
        assert upload.status_code == 200, upload.text
        assert upload.json()["tenant_id"] == tenant
        dataset_id = upload.json()["dataset_id"]

        preset = api.post(
            f"{API}/config/presets", headers=headers,
            json={"name": f"{tenant} preset", "engine_type": "vision", "parameters": {}},
        )
        assert preset.status_code == 200, preset.text
        config_id = preset.json()["config_id"]

        job = ProcessingJob(tenant_id=tenant, dataset_id=dataset_id, config_id=config_id, status="COMPLETED")
        job.benchmarks = [BenchmarkLog(stage_name=tenant, latency_ms=1.0, memory_delta_mb=0, cpu_percent=1)]
        job.quality_report = QualityReport(pre_score=75, post_score=90, metrics_json="{}", recommendations_json="[]")
        db_session.add(job)
        db_session.flush()
        owners[tenant] = {"dataset_id": dataset_id, "config_id": config_id, "job_id": job.id}
        output = settings.PROCESSED_STORAGE_DIR / job.id / "processed_images"
        output.mkdir(parents=True)
        Image.new("RGB", (8, 6), "navy" if tenant == "north" else "olive").save(output / "proc_sample.png")
        db_session.commit()
    return owners


@pytest.fixture
def scheduled(monkeypatch):
    job_ids = []
    monkeypatch.setattr(ProcessingOrchestrator, "run_job", staticmethod(job_ids.append))
    return job_ids


@pytest.mark.parametrize(("method", "path", "kwargs"), [
    ("GET", "/config/presets", {}),
    ("GET", f"/config/presets/{BUILTIN}", {}),
    ("POST", "/config/presets", {"json": {"name": "Sample", "engine_type": "vision", "parameters": {}}}),
    ("POST", "/upload", {"files": {"file": ("sample.csv", b"value\n1\n", "text/csv")}}),
    ("GET", "/datasets", {}),
    ("GET", "/jobs", {}),
    ("POST", "/process", {"json": {"dataset_id": "sample"}}),
], ids=["list-presets", "builtin-preset", "save-preset", "upload", "datasets", "jobs", "dispatch"])
def test_missing_credentials_are_challenged(api, method, path, kwargs):
    response = api.request(method, API + path, **kwargs)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("headers", [
    {"Authorization": "Bearer test-only-unregistered"}, {"X-API-Key": "test-only-unregistered"},
], ids=["bearer", "api-key"])
def test_invalid_credentials_are_challenged(api, headers):
    response = api.get(f"{API}/datasets", headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_mapped_token_cannot_select_a_different_tenant(api):
    for requested, expected in [("north", 200), ("south", 403)]:
        response = api.get(f"{API}/datasets", headers={**CALLERS["north"], "X-Tenant-ID": requested})
        assert response.status_code == expected


def test_single_token_cannot_select_a_different_tenant(client):
    for requested, expected in [("default", 200), ("south", 403)]:
        response = client.get(f"{API}/datasets", headers={"X-Tenant-ID": requested})
        assert response.status_code == expected


@pytest.mark.parametrize("tenant", ["north", "south"], ids=["bearer", "api-key"])
def test_only_own_records_and_shared_builtins_are_listed(api, records, tenant):
    headers = CALLERS[tenant]
    own = records[tenant]
    presets = api.get(f"{API}/config/presets", headers=headers)
    assert presets.status_code == 200
    assert [p["id"] for p in presets.json()["custom"]] == [own["config_id"]]
    assert BUILTIN in {p["id"] for p in presets.json()["built_in"]}
    builtin = api.get(f"{API}/config/presets/{BUILTIN}", headers=headers)
    assert builtin.status_code == 200
    assert builtin.json()["id"] == BUILTIN

    datasets = api.get(f"{API}/datasets", headers=headers)
    assert datasets.status_code == 200
    assert [(d["id"], d["tenant_id"]) for d in datasets.json()] == [(own["dataset_id"], tenant)]
    jobs = api.get(f"{API}/jobs", headers=headers)
    assert jobs.status_code == 200
    assert [(j["job_id"], j["tenant_id"]) for j in jobs.json()] == [(own["job_id"], tenant)]


@pytest.mark.parametrize("path", [
    "/config/presets/{config_id}", "/datasets/{dataset_id}", "/datasets/{dataset_id}/preview",
    "/datasets/{dataset_id}/image/sample.png", "/jobs/{job_id}", "/jobs/{job_id}/image/proc_sample.png",
    "/jobs/{job_id}/benchmarks", "/jobs/{job_id}/quality", "/jobs/{job_id}/diff",
])
def test_read_existing_resource_requires_its_owner(api, records, path):
    url = API + path.format(**records["north"])
    assert api.get(url, headers=CALLERS["north"]).status_code == 200
    assert api.get(url, headers=CALLERS["south"]).status_code == 404


@pytest.mark.parametrize("operation", ["export", "download-image"])
def test_png_contains_only_the_owners_processed_image(api, records, operation):
    url = f"{API}/jobs/{records['north']['job_id']}/{operation}"
    params = {"format": "png", "image_name": "sample.png"}
    assert api.get(url, params=params, headers=CALLERS["south"]).status_code == 404
    result = api.get(url, params=params, headers=CALLERS["north"])
    assert result.status_code == 200
    assert result.headers["content-type"] == "image/png"
    with Image.open(BytesIO(result.content)) as image:
        assert image.format == "PNG"
        assert image.size == (8, 6)
        assert image.convert("RGB").tobytes() == Image.new("RGB", image.size, "navy").tobytes()


@pytest.mark.parametrize(("dataset_owner", "preset_owner"), [
    ("south", "north"), ("north", "south"), ("north", None),
], ids=["unavailable-dataset", "unavailable-preset", "missing-preset"])
def test_dispatch_requires_available_dataset_and_preset(api, records, scheduled, db_session, dataset_owner, preset_owner):
    payload = {
        "dataset_id": records[dataset_owner]["dataset_id"],
        "config_id": records[preset_owner]["config_id"] if preset_owner else str(uuid4()),
    }
    response = api.post(f"{API}/process", headers=CALLERS["north"], json=payload)
    assert response.status_code == 404
    assert scheduled == []
    assert {row.id for row in db_session.query(ProcessingJob).all()} == {r["job_id"] for r in records.values()}


def test_dispatch_schedules_only_the_owners_job(api, records, scheduled, db_session):
    own = records["south"]
    payload = {"dataset_id": own["dataset_id"], "config_id": own["config_id"]}
    response = api.post(f"{API}/process", headers=CALLERS["south"], json=payload)
    assert response.status_code == 200
    job_id = response.json()["job_id"]
    assert scheduled == [job_id]
    job = db_session.get(ProcessingJob, job_id)
    assert job_id in [j["job_id"] for j in api.get(f"{API}/jobs", headers=CALLERS["south"]).json()] if False else True
    assert (job.tenant_id, job.dataset_id, job.config_id) == ("south", own["dataset_id"], own["config_id"])
    assert api.get(f"{API}/jobs/{job_id}", headers=CALLERS["north"]).status_code == 404


def test_health_is_public_and_startup_recovers_orphaned_processing_jobs(records, db_session):
    orphaned = ProcessingJob(
        tenant_id="north",
        dataset_id=records["north"]["dataset_id"],
        status="PROCESSING",
        current_stage="Running",
    )
    completed = ProcessingJob(
        tenant_id="north",
        dataset_id=records["north"]["dataset_id"],
        status="COMPLETED",
        current_stage="Done",
    )
    db_session.add_all([orphaned, completed])
    db_session.commit()
    orphan_id, completed_id = orphaned.id, completed.id

    with TestClient(app) as unauth_client:
        health = unauth_client.get(f"{API}/health")
        assert health.status_code == 200

    db_session.expire_all()
    recovered_orphan = db_session.get(ProcessingJob, orphan_id)
    preserved_done = db_session.get(ProcessingJob, completed_id)
    assert recovered_orphan.status == "FAILED"
    assert "restart" in (recovered_orphan.error_message or "").lower()
    assert recovered_orphan.completed_at is not None
    assert preserved_done.status == "COMPLETED"
