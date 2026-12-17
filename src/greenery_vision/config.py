"""config.toml → a Settings object with resolved paths."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    root: Path
    raw: dict

    def path(self, value: str) -> Path:
        p = Path(value).expanduser()
        return p if p.is_absolute() else self.root / p

    def __getitem__(self, section: str) -> dict:
        return self.raw.get(section, {})

    @property
    def classes(self) -> list[str]:
        return list(self.raw.get("classes", ["fruit", "leaf"]))

    # fixed layout inside the repo
    @property
    def dataset(self) -> Path: return self.root / "dataset"
    @property
    def images(self) -> Path: return self.dataset / "images"
    @property
    def human_labels(self) -> Path: return self.dataset / "labels" / "human"
    @property
    def auto_labels(self) -> Path: return self.dataset / "labels" / "auto"
    @property
    def test_dir(self) -> Path: return self.dataset / "test"
    @property
    def models(self) -> Path: return self.root / "models"
    @property
    def rounds(self) -> Path: return self.root / "rounds"
    @property
    def teacher(self) -> Path: return self.models / "teacher.pt"


def load_settings(path: Path | None = None, root: Path | None = None) -> Settings:
    if root is None:                      # a config elsewhere = a separate working folder
        root = path.resolve().parent if path else ROOT
    path = path or root / "config.toml"
    with path.open("rb") as f:
        return Settings(root=root, raw=tomllib.load(f))
