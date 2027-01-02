from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

FOLDER_NAME = "線性回歸"
NOTEBOOK_NAME = "線性回歸.ipynb"
BRIEF_NAME = "委託.html"
BEGINNER_NOTEBOOK_NAME = "高麗菜猜價_入門.ipynb"
ADVANCED_NOTEBOOK_NAME = "高麗菜猜價_進階.ipynb"
SUBMISSION_TOOLS_NAME = "cabbage.py"
WIDGETS_NAME = "market.py"
ROOT_FILES = (
    NOTEBOOK_NAME,
    BRIEF_NAME,
    BEGINNER_NOTEBOOK_NAME,
    ADVANCED_NOTEBOOK_NAME,
    SUBMISSION_TOOLS_NAME,
    WIDGETS_NAME,
)
DATA_FILES = ("ex1data1.csv", "ex1data2.csv", "taipei2_cabbage.csv", "taipei2_cabbage_past.csv", "cabbage_quiz.json")
PACKAGES = ("numpy", "matplotlib", "scikit-learn", "ipykernel", "ipywidgets")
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
            return MaterializeResult("failed", f"沒有留下線性回歸實驗夾：{exc}")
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
            f"已寫入線性回歸實驗夾，並裝上相依。全部教材都在裡面，不用再裝。先打開 {NOTEBOOK_NAME}。"
            f"接了委託以後，入門班打開 {BEGINNER_NOTEBOOK_NAME}，進階班打開 {BRIEF_NAME} 和 {ADVANCED_NOTEBOOK_NAME}。",
        )
    message = "已有線性回歸實驗夾，未覆寫。已補上相依。"
    missing = _missing(destination)
    if missing:
        message += (
            f"實驗夾裡少了：{'、'.join(missing)}。"
            f"請把「{FOLDER_NAME}」資料夾改成別的名字，再裝一次，就會拿到全部的檔案。你寫過的內容留在改名的資料夾裡。"
        )
    return MaterializeResult("skipped", message)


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
        data_dir = staging / "data"
        data_dir.mkdir()
        for name in DATA_FILES:
            source = source_dir / "data" / name
            if not source.is_file():
                raise FileNotFoundError(source)
            shutil.copy2(source, data_dir / name)
        if not _is_complete(staging):
            raise FileNotFoundError("實驗夾不完整")
        staging.rename(destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        if destination.exists() and not _is_complete(destination):
            shutil.rmtree(destination, ignore_errors=True)
        raise


def _is_complete(folder: Path) -> bool:
    return not _missing(folder)


def _missing(folder: Path) -> list[str]:
    names = [*ROOT_FILES, *(f"data/{name}" for name in DATA_FILES)]
    return [name for name in names if not (folder / name).is_file()]
