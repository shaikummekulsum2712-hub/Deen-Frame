# WHAT: The project endpoints: create, list, get one, update, delete, and save an OutputSpec.
# WHY:  This is the first vertical slice from the plan: create project -> save -> display.
#       Later phases (upload, transcript, script) all hang off /api/projects/{id}/...
# HOW:  An APIRouter groups the routes under /api/projects. Each function takes a database
#       session from get_db, does a simple query, and returns the row. response_model makes
#       FastAPI convert the database object into ProjectResponse JSON.
#       Logic stays inside the route functions on purpose, it is short enough to read.

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Project
from app.schemas import OutputSpec, ProjectCreate, ProjectResponse, ProjectUpdate

router = APIRouter(prefix="/api/projects", tags=["projects"])


def get_project_or_404(db: Session, project_id: int) -> Project:
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


@router.post("", response_model=ProjectResponse, status_code=201)
def create_project(data: ProjectCreate, db: Session = Depends(get_db)):
    project = Project(title=data.title, domain=data.domain.value)
    db.add(project)
    db.commit()
    return project


@router.get("", response_model=list[ProjectResponse])
def list_projects(db: Session = Depends(get_db)):
    # newest first, matches the dashboard "recent projects"
    return db.scalars(select(Project).order_by(Project.created_at.desc())).all()


@router.get("/{project_id}", response_model=ProjectResponse)
def get_project(project_id: int, db: Session = Depends(get_db)):
    return get_project_or_404(db, project_id)


@router.patch("/{project_id}", response_model=ProjectResponse)
def update_project(project_id: int, data: ProjectUpdate, db: Session = Depends(get_db)):
    project = get_project_or_404(db, project_id)
    if data.title is not None:
        project.title = data.title
    if data.status is not None:
        project.status = data.status.value
    db.commit()
    return project


@router.put("/{project_id}/output-spec", response_model=ProjectResponse)
def save_output_spec(project_id: int, spec: OutputSpec, db: Session = Depends(get_db)):
    project = get_project_or_404(db, project_id)
    if spec.domain.value != project.domain:
        raise HTTPException(status_code=422, detail="OutputSpec domain must match the project domain")
    project.output_type = spec.output_type.value
    project.output_spec = spec.model_dump(mode="json")
    db.commit()
    return project


@router.delete("/{project_id}", status_code=204)
def delete_project(project_id: int, db: Session = Depends(get_db)):
    project = get_project_or_404(db, project_id)
    db.delete(project)
    db.commit()
