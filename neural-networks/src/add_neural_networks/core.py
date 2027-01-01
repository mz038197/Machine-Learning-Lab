from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

FOLDER_NAME = "神經網路"
NOTEBOOK_NAME = "神經網路.ipynb"
BRIEF_NAME = "委託.html"
GRADE_NOTEBOOK_NAME = "體能等級.ipynb"
ROOT_FILES = (NOTEBOOK_NAME, BRIEF_NAME, GRADE_NOTEBOOK_NAME)
DATA_FILES = ("body_performance.csv",)
IMAGE_FILES = ("roasting.jpg", "flow.png", "neuron_linear.png", "neuron_sigmoid.png", "network.png")
PACKAGES = ("numpy", "matplotlib", "tensorflow", "ipykernel")
PROJECT_NAME = "student-project"


@dataclass(frozen=True)
class MaterializeResult:
    status: str
    message: str


def default_source_dir() -> Path:
    packaged = Path(__file__).resolve().parent / "experiment"
    if (packaged / NOTEBOOK_NAME).is_file():
        return packaged
    raise FileNotFoundError("找不到實驗本。")


def run_uv(args: list[str]) -> None:
    # uv 一律輸出 UTF-8。照 Windows 的預設編碼讀，遇到中文路徑會出錯。
    completed = subprocess.run(
        args, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(detail or f"指令結束碼 {completed.returncode}")


def materialize(
    project_root: Path,
    *,
    source_dir: Path,
    run_uv: Callable[[list[str]], None],
) -> MaterializeResult:
    root = project_root.resolve()
    destination = root / FOLDER_NAME
    wrote = False
    if not destination.exists():
        try:
            _place_experiment(root, source_dir)
        except OSError as exc:
            return MaterializeResult("failed", f"沒有留下神經網路實驗夾：{exc}")
        wrote = True
    try:
        _install_dependencies(root, run_uv)
    except RuntimeError as exc:
        if wrote:
            return MaterializeResult("failed", f"實驗夾已寫入，但相依沒裝上：{exc}")
        return MaterializeResult("failed", f"未覆寫實驗夾。相依沒裝上：{exc}")
    if wrote:
        return MaterializeResult(
            "written",
            "已寫入神經網路實驗夾，並裝上相依。實驗本做完後，用瀏覽器打開同資料夾的 委託.html。",
        )
    return MaterializeResult("skipped", "已有神經網路實驗夾，未覆寫。已補上相依。")


def _install_dependencies(root: Path, run_uv: Callable[[list[str]], None]) -> None:
    directory = str(root)
    if not (root / "pyproject.toml").is_file():
        run_uv(
            [
                "uv",
                "init",
                # uv 預設拿資料夾名稱當專案名稱，中文名稱會失敗，所以固定一個。
                "--name",
                PROJECT_NAME,
                "--bare",
                "--vcs",
                "none",
                "--no-workspace",
                "--directory",
                directory,
            ]
        )
    run_uv(["uv", "add", "--directory", directory, *PACKAGES])


def _place_experiment(root: Path, source_dir: Path) -> None:
    destination = root / FOLDER_NAME
    staging = root / f".{FOLDER_NAME}.partial"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        for name in ROOT_FILES:
            source = source_dir / name
            if not source.is_file():
                raise FileNotFoundError(source)
            shutil.copy2(source, staging / name)
        for subdir, names in (("data", DATA_FILES), ("images", IMAGE_FILES)):
            target_dir = staging / subdir
            target_dir.mkdir()
            for name in names:
                source = source_dir / subdir / name
                if not source.is_file():
                    raise FileNotFoundError(source)
                shutil.copy2(source, target_dir / name)
        if not _is_complete(staging):
            raise FileNotFoundError("實驗夾不完整")
        staging.rename(destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        if destination.exists() and not _is_complete(destination):
            shutil.rmtree(destination, ignore_errors=True)
        raise


def _is_complete(folder: Path) -> bool:
    return (
        all((folder / name).is_file() for name in ROOT_FILES)
        and all((folder / "data" / name).is_file() for name in DATA_FILES)
        and all((folder / "images" / name).is_file() for name in IMAGE_FILES)
    )
