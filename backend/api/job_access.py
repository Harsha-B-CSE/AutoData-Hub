"""The job and its input must both belong to the caller before serving any artifacts."""

from fastapi import HTTPException
from sqlalchemy.orm import Session

from backend.db.models import Dataset, ProcessingJob


def owned_jobs(db: Session, tenant: str):
    return db.query(ProcessingJob, Dataset).join(Dataset, Dataset.id == ProcessingJob.dataset_id).filter(
        ProcessingJob.tenant_id == tenant, Dataset.tenant_id == tenant,
    )


def require_job(db: Session, tenant: str, job_id: str):
    row = owned_jobs(db, tenant).filter(ProcessingJob.id == job_id).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return row
