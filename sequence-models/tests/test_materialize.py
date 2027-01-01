import sys
from pathlib import Path

import pytest

from add_sequence_models.core import default_source_dir, materialize, run_uv

NOTEBOOK = "序列模型.ipynb"
PACKAGES = ["numpy", "matplotlib", "tensorflow", "ipykernel"]


def _source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir(parents=True)
    (source / NOTEBOOK).write_text("notebook", encoding="utf-8")
    return source


def _runner(calls: list[list[str]]):
    def run(args: list[str]) -> None:
        calls.append(args)

    return run


def test_writes_experiment_folder_and_adds_packages(tmp_path: Path) -> None:
    project = tmp_path / "student"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='student'\n", encoding="utf-8")
    calls: list[list[str]] = []

    result = materialize(project, source_dir=_source(tmp_path), run_uv=_runner(calls))

    folder = project / "序列模型"
    assert result.status == "written"
    assert (folder / NOTEBOOK).read_text(encoding="utf-8") == "notebook"
    assert calls == [
        ["uv", "add", "--directory", str(project), *PACKAGES],
    ]


def test_inits_uv_project_when_pyproject_is_missing(tmp_path: Path) -> None:
    project = tmp_path / "student"
    project.mkdir()
    calls: list[list[str]] = []

    materialize(project, source_dir=_source(tmp_path), run_uv=_runner(calls))

    assert calls[0] == [
        "uv",
        "init",
        "--name",
        "student-project",
        "--bare",
        "--vcs",
        "none",
        "--no-workspace",
        "--directory",
        str(project),
    ]
    assert calls[1][0:3] == ["uv", "add", "--directory"]
    assert calls[1][3] == str(project)


def test_existing_folder_is_left_alone_while_packages_are_added(tmp_path: Path) -> None:
    project = tmp_path / "student"
    folder = project / "序列模型"
    folder.mkdir(parents=True)
    (project / "pyproject.toml").write_text("x", encoding="utf-8")
    (folder / NOTEBOOK).write_text("student edit", encoding="utf-8")
    calls: list[list[str]] = []

    result = materialize(project, source_dir=_source(tmp_path), run_uv=_runner(calls))

    assert result.status == "skipped"
    assert (folder / NOTEBOOK).read_text(encoding="utf-8") == "student edit"
    assert calls[0][1] == "add"


def test_missing_notebook_leaves_no_folder(tmp_path: Path) -> None:
    project = tmp_path / "student"
    project.mkdir()
    (project / "pyproject.toml").write_text("x", encoding="utf-8")
    source = _source(tmp_path)
    (source / NOTEBOOK).unlink()
    calls: list[list[str]] = []

    result = materialize(project, source_dir=source, run_uv=_runner(calls))

    assert result.status == "failed"
    assert not (project / "序列模型").exists()
    assert not (project / ".序列模型.partial").exists()
    assert calls == []


def test_failed_package_install_keeps_a_complete_folder(tmp_path: Path) -> None:
    project = tmp_path / "student"
    project.mkdir()
    (project / "pyproject.toml").write_text("x", encoding="utf-8")

    def run_uv(args: list[str]) -> None:
        raise RuntimeError("uv add failed")

    result = materialize(project, source_dir=_source(tmp_path), run_uv=run_uv)

    assert result.status == "failed"
    assert (project / "序列模型" / NOTEBOOK).is_file()


def test_uses_the_given_directory_not_a_parent_project(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    project = parent / "child"
    project.mkdir(parents=True)
    (parent / "pyproject.toml").write_text("parent", encoding="utf-8")
    calls: list[list[str]] = []

    materialize(project, source_dir=_source(tmp_path), run_uv=_runner(calls))

    assert all(str(parent) not in arg or str(project) in arg for call in calls for arg in call)
    assert calls[0][-1] == str(project)


def test_does_not_touch_other_experiment_folders(tmp_path: Path) -> None:
    project = tmp_path / "student"
    cnn = project / "卷積神經網路"
    cnn.mkdir(parents=True)
    (cnn / "卷積神經網路.ipynb").write_text("keep-cnn", encoding="utf-8")
    (project / "pyproject.toml").write_text("x", encoding="utf-8")

    result = materialize(project, source_dir=_source(tmp_path), run_uv=_runner([]))

    assert result.status == "written"
    assert (cnn / "卷積神經網路.ipynb").read_text(encoding="utf-8") == "keep-cnn"
    assert (project / "序列模型" / NOTEBOOK).is_file()


def test_packaged_source_has_the_notebook() -> None:
    assert (default_source_dir() / NOTEBOOK).is_file()


def test_uv_output_is_read_as_utf8() -> None:
    script = "import sys; sys.stderr.buffer.write('找不到 D:/小菜園'.encode('utf-8')); sys.exit(1)"
    with pytest.raises(RuntimeError, match="找不到 D:/小菜園"):
        run_uv([sys.executable, "-c", script])
