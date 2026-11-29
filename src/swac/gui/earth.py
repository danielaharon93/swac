"""The textured Earth of the playground's 3D view."""

import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageOps
from tvtk.api import tvtk

from swac import paths

EARTH_TEXTURE_URL = (
    "https://eoimages.gsfc.nasa.gov/images/imagerecords/57000/57735/"
    "land_ocean_ice_cloud_2048.jpg"
)
EARTH_TEXTURE_PATH = paths.user_dir() / "earth_texture.jpg"
EARTH_RADIUS_KM = 6371.0


def ensure_earth_texture(path: Path = EARTH_TEXTURE_PATH) -> Path | None:
    """Download and cache the Earth texture image if not already present.
    Returns None (instead of raising) if it can't be obtained, so the caller
    can fall back to a plain sphere.

    The image is mirrored horizontally on download: VTK's TexturedSphereSource
    parametrizes longitude with the opposite handedness of geographic
    (east-positive) longitude, so an unmirrored equirectangular map ends up
    east-west flipped once wrapped onto the sphere. Combined with the
    actor.rotate_y(180) applied in add_earth(), this makes the sphere's
    surface line up exactly with ITRS (Earth-fixed) coordinates - verified
    numerically to sub-degree accuracy against the raw VTK mesh geometry."""
    if path.exists():
        return path

    try:
        response = requests.get(EARTH_TEXTURE_URL, timeout=(5, 30))
        response.raise_for_status()
        mirrored = ImageOps.mirror(Image.open(BytesIO(response.content)))
        mirrored.save(path, format="JPEG", quality=90)
    except (requests.RequestException, OSError) as exc:
        print(f"Could not get the Earth texture ({type(exc).__name__}); the 3D view uses a plain sphere "
              f"(only its look; the simulation is not affected). To add it, save a mirrored 2:1 world map as "
              f"{path} (see the README).", file=sys.stderr)
        return None

    return path


def add_earth(scene_model, texture_path: Path | None) -> None:
    """Add an Earth sphere to the scene, textured with a world map when
    available, otherwise a plain colored sphere."""
    if texture_path is not None:
        sphere = tvtk.TexturedSphereSource(
            radius=EARTH_RADIUS_KM, theta_resolution=120, phi_resolution=120
        )
        reader = tvtk.JPEGReader(file_name=str(texture_path))
        texture = tvtk.Texture(input_connection=reader.output_port, interpolate=1)
        mapper = tvtk.PolyDataMapper(input_connection=sphere.output_port)
        actor = tvtk.Actor(mapper=mapper, texture=texture)
        # Pole + prime-meridian correction so the (mirrored) texture matches
        # ITRS axes - see ensure_earth_texture() for the derivation.
        actor.rotate_y(180)
        scene_model.add_actor(actor)
        return

    phi, theta = np.mgrid[0 : np.pi : 101j, 0 : 2 * np.pi : 101j]
    x = EARTH_RADIUS_KM * np.sin(phi) * np.cos(theta)
    y = EARTH_RADIUS_KM * np.sin(phi) * np.sin(theta)
    z = EARTH_RADIUS_KM * np.cos(phi)
    scene_model.mlab.mesh(x, y, z, color=(0.2, 0.45, 0.85))
