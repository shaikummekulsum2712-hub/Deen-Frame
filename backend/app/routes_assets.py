# WHAT: The website's endpoints for your pictures: see the background and character poses, upload
#       new ones, delete a pose, and get the same warnings as `python -m engine.check_assets`.
# WHY:  Copying files into folders by hand is easy to get wrong (wrong name, not transparent,
#       placeholders left behind). The page does it for you and checks each picture as it arrives.
# HOW:  GET    /api/assets                   background + poses (size, url) + warnings
#       POST   /api/assets/background        upload the 9:16 background (saved as background.png)
#       POST   /api/assets/poses             upload a pose picture + its name (saved as characters/<name>.png)
#       DELETE /api/assets/poses/{name}      remove a pose
#       GET    /api/assets/background.png and /api/assets/poses/{name}.png   the pictures themselves
#       Every upload is opened with Pillow (proof it is really an image), made into a PNG and
#       limited in size. Pose names are restricted to a-z, 0-9, - and _ so they are safe as file
#       names and easy for ChatGPT to copy exactly.

import io
import re

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

from app import routes_runs
from engine.cards import list_poses
from engine.check_assets import check

router = APIRouter(prefix="/api/assets", tags=["assets"])

MAX_IMAGE_MB = 20
MAX_SIDE = 4000  # bigger pictures are shrunk: no video needs more than this
NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,29}$")


def read_image(file: UploadFile, mode: str) -> Image.Image:
    data = file.file.read(MAX_IMAGE_MB * 1024 * 1024 + 1)
    if len(data) > MAX_IMAGE_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"The picture is bigger than {MAX_IMAGE_MB} MB")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception:
        raise HTTPException(status_code=400, detail="That file is not a readable picture (use PNG or JPG)")
    image = image.convert(mode)
    if max(image.size) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE))
    return image


def describe(path) -> dict:
    with Image.open(path) as image:
        return {"width": image.width, "height": image.height, "version": int(path.stat().st_mtime)}


@router.get("")
def list_assets():
    folder = routes_runs.assets_dir()
    background = folder / "background.png"
    return {
        "background": describe(background) if background.exists() else None,
        "poses": [{"name": name, **describe(path)} for name, path in list_poses(folder).items()],
        "checks": check(folder),
    }


@router.post("/background", status_code=201)
def upload_background(file: UploadFile = File(...)):
    image = read_image(file, "RGB")
    folder = routes_runs.assets_dir()
    folder.mkdir(parents=True, exist_ok=True)
    image.save(folder / "background.png", "PNG")
    return {"ok": True}


@router.post("/poses", status_code=201)
def upload_pose(file: UploadFile = File(...), name: str = Form(...)):
    name = name.strip().lower().replace(" ", "-")
    if not NAME_PATTERN.match(name):
        raise HTTPException(status_code=400, detail="Pose name: letters, numbers, - and _ only (for example neutral, explaining)")
    image = read_image(file, "RGBA")
    folder = routes_runs.assets_dir() / "characters"
    folder.mkdir(parents=True, exist_ok=True)
    old = list_poses(routes_runs.assets_dir()).get(name)
    if old is not None and old.parent == folder:
        old.unlink()  # replaces a pose of the same name, whatever its file extension was
    image.save(folder / f"{name}.png", "PNG")
    return {"ok": True, "name": name}


@router.delete("/poses/{name}")
def delete_pose(name: str):
    path = list_poses(routes_runs.assets_dir()).get(name) if NAME_PATTERN.match(name) else None
    if path is None:
        raise HTTPException(status_code=404, detail="Pose not found")
    path.unlink()
    return {"ok": True}


@router.get("/background.png")
def get_background():
    path = routes_runs.assets_dir() / "background.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No background yet")
    return FileResponse(path, media_type="image/png")


@router.get("/poses/{name}.png")
def get_pose(name: str):
    path = list_poses(routes_runs.assets_dir()).get(name) if NAME_PATTERN.match(name) else None
    if path is None:
        raise HTTPException(status_code=404, detail="Pose not found")
    return FileResponse(path, media_type="image/png")
