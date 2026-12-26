from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import small_data
from film_intelligence import ratings, settings


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    """The invented catalogue, read once through the same door as the real one."""
    folder = tmp_path_factory.mktemp("films")
    planted = small_data.write(folder / "raw")
    settings.RAW, settings.ARTIFACTS = folder / "raw", folder / "artifacts"
    settings.STORE, settings.WAREHOUSE = settings.ARTIFACTS / "store", settings.ARTIFACTS / "warehouse.duckdb"
    ratings.FILMS = small_data.FILMS
    planted["read"] = ratings.read(films=small_data.FILMS)
    planted["r"] = ratings.load()
    return planted
