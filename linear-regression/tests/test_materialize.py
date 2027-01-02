import json
import re
import sys
from pathlib import Path

import pytest

from add_linear_regression.core import DATA_FILES, ROOT_FILES, default_source_dir, materialize, run_uv

NOTEBOOK = "線性回歸.ipynb"
PACKAGES = ["numpy", "matplotlib", "scikit-learn", "ipykernel", "ipywidgets"]


def _source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    (source / "data").mkdir(parents=True)
    (source / NOTEBOOK).write_text("notebook", encoding="utf-8")
    (source / "委託.html").write_text("brief", encoding="utf-8")
    (source / "高麗菜猜價_進階.ipynb").write_text("advanced", encoding="utf-8")
    (source / "cabbage.py").write_text("tools", encoding="utf-8")
    (source / "高麗菜猜價_入門.ipynb").write_text("beginner", encoding="utf-8")
    (source / "market.py").write_text("market", encoding="utf-8")
    (source / "data" / "ex1data1.csv").write_text("1,2\n", encoding="utf-8")
    (source / "data" / "ex1data2.csv").write_text("3,4,5\n", encoding="utf-8")
    (source / "data" / "taipei2_cabbage.csv").write_text("cabbage\n", encoding="utf-8")
    (source / "data" / "taipei2_cabbage_past.csv").write_text("past\n", encoding="utf-8")
    (source / "data" / "cabbage_quiz.json").write_text("quiz", encoding="utf-8")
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

    folder = project / "線性回歸"
    assert result.status == "written"
    assert (folder / NOTEBOOK).read_text(encoding="utf-8") == "notebook"
    assert (folder / "委託.html").read_text(encoding="utf-8") == "brief"
    assert (folder / "高麗菜猜價_進階.ipynb").read_text(encoding="utf-8") == "advanced"
    assert (folder / "cabbage.py").read_text(encoding="utf-8") == "tools"
    assert (folder / "高麗菜猜價_入門.ipynb").read_text(encoding="utf-8") == "beginner"
    assert (folder / "market.py").read_text(encoding="utf-8") == "market"
    assert (folder / "data" / "ex1data1.csv").read_text(encoding="utf-8") == "1,2\n"
    assert (folder / "data" / "ex1data2.csv").read_text(encoding="utf-8") == "3,4,5\n"
    assert (folder / "data" / "taipei2_cabbage.csv").read_text(encoding="utf-8") == "cabbage\n"
    assert (folder / "data" / "taipei2_cabbage_past.csv").read_text(encoding="utf-8") == "past\n"
    assert (folder / "data" / "cabbage_quiz.json").read_text(encoding="utf-8") == "quiz"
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
    folder = project / "線性回歸"
    (folder / "data").mkdir(parents=True)
    (project / "pyproject.toml").write_text("x", encoding="utf-8")
    (folder / NOTEBOOK).write_text("student edit", encoding="utf-8")
    calls: list[list[str]] = []

    result = materialize(project, source_dir=_source(tmp_path), run_uv=_runner(calls))

    assert result.status == "skipped"
    assert (folder / NOTEBOOK).read_text(encoding="utf-8") == "student edit"
    assert not (folder / "委託.html").exists()
    assert not (folder / "data" / "ex1data1.csv").exists()
    assert calls[0][1] == "add"
    assert "高麗菜猜價_入門.ipynb、高麗菜猜價_進階.ipynb" in result.message
    assert "data/ex1data1.csv" in result.message
    assert "改成別的名字，再裝一次" in result.message


def test_folder_from_before_the_past_prices_is_asked_to_rename(tmp_path: Path) -> None:
    source = _source(tmp_path)
    materialize(tmp_path, source_dir=source, run_uv=_runner([]))
    (tmp_path / "線性回歸" / "data" / "taipei2_cabbage_past.csv").unlink()
    again = materialize(tmp_path, source_dir=source, run_uv=_runner([]))
    assert "少了：data/taipei2_cabbage_past.csv。" in again.message
    assert "改成別的名字，再裝一次" in again.message


def test_second_install_of_a_complete_folder_does_not_ask_to_rename(tmp_path: Path) -> None:
    source = _source(tmp_path)
    materialize(tmp_path, source_dir=source, run_uv=_runner([]))
    again = materialize(tmp_path, source_dir=source, run_uv=_runner([]))
    assert again.status == "skipped"
    assert "少了" not in again.message


def test_shipped_files_and_messages_use_only_names_that_exist(tmp_path: Path) -> None:
    source = default_source_dir()
    shipped = {*ROOT_FILES, *DATA_FILES, "交件檔.json"}
    message = materialize(tmp_path, source_dir=source, run_uv=_runner([])).message
    texts = {name: (source / name).read_text(encoding="utf-8") for name in ROOT_FILES} | {"安裝訊息": message}
    for name, text in texts.items():
        mentioned = set(re.findall(r"[\w.]+\.(?:ipynb|html|json|csv)\b", text))
        assert mentioned <= shipped, f"{name} 寫了不存在的檔名"
        assert "菜市場入門" not in text
    for name in (NOTEBOOK, "高麗菜猜價_入門.ipynb", "高麗菜猜價_進階.ipynb", "委託.html"):
        assert name in message


def test_incomplete_write_removes_the_folder(tmp_path: Path) -> None:
    project = tmp_path / "student"
    project.mkdir()
    (project / "pyproject.toml").write_text("x", encoding="utf-8")
    source = _source(tmp_path)
    (source / "data" / "ex1data2.csv").unlink()
    calls: list[list[str]] = []

    result = materialize(project, source_dir=source, run_uv=_runner(calls))

    assert result.status == "failed"
    assert not (project / "線性回歸").exists()
    assert calls == []


def test_failed_package_install_keeps_a_complete_folder(tmp_path: Path) -> None:
    project = tmp_path / "student"
    project.mkdir()
    (project / "pyproject.toml").write_text("x", encoding="utf-8")

    def run_uv(args: list[str]) -> None:
        raise RuntimeError("uv add failed")

    result = materialize(project, source_dir=_source(tmp_path), run_uv=run_uv)

    assert result.status == "failed"
    assert (project / "線性回歸" / NOTEBOOK).is_file()
    assert (project / "線性回歸" / "data" / "ex1data2.csv").is_file()


def test_uses_the_given_directory_not_a_parent_project(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    project = parent / "child"
    project.mkdir(parents=True)
    (parent / "pyproject.toml").write_text("parent", encoding="utf-8")
    calls: list[list[str]] = []

    materialize(project, source_dir=_source(tmp_path), run_uv=_runner(calls))

    assert all(str(parent) not in arg or str(project) in arg for call in calls for arg in call)
    assert calls[0][-1] == str(project)


class _FakeNumpy:
    @staticmethod
    def loadtxt(path, delimiter=",", skiprows=0, encoding="utf-8"):
        return Path(path).read_text(encoding="utf-8")


def _load_load_data():
    notebook = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "add_linear_regression"
        / "experiment"
        / NOTEBOOK
    )
    document = json.loads(notebook.read_text(encoding="utf-8"))
    for cell in document["cells"]:
        source = "".join(cell.get("source", []))
        if "def loadData" in source:
            start = source.index("def loadData")
            end = source.index("\nrows = loadData")
            namespace: dict[str, object] = {
                "Path": Path,
                "np": _FakeNumpy(),
            }
            exec(source[start:end], namespace)
            return namespace
    raise AssertionError("notebook 裡沒有 loadData")


def test_notebook_uses_data_beside_itself_not_a_root_decoy(tmp_path: Path, monkeypatch) -> None:
    namespace = _load_load_data()
    loadData = namespace["loadData"]
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "ex1data1.csv").write_text("old", encoding="utf-8")
    experiment = tmp_path / "線性回歸"
    (experiment / "data").mkdir(parents=True)
    (experiment / NOTEBOOK).write_text("notebook", encoding="utf-8")
    (experiment / "data" / "ex1data1.csv").write_text("student", encoding="utf-8")
    namespace["__vsc_ipynb_file__"] = str(experiment / NOTEBOOK)
    monkeypatch.chdir(tmp_path)

    assert loadData("ex1data1.csv") == "student"


def test_notebook_in_tool_directory_ignores_repo_root_data(tmp_path: Path, monkeypatch) -> None:
    namespace = _load_load_data()
    loadData = namespace["loadData"]
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "ex1data1.csv").write_text("course", encoding="utf-8")
    tool = tmp_path / "linear-regression"
    (tool / "data").mkdir(parents=True)
    (tool / NOTEBOOK).write_text("notebook", encoding="utf-8")
    (tool / "data" / "ex1data1.csv").write_text("tool", encoding="utf-8")
    namespace["__vsc_ipynb_file__"] = str(tool / NOTEBOOK)
    monkeypatch.chdir(tmp_path)

    assert loadData("ex1data1.csv") == "tool"


def test_editor_notebook_path_uses_that_folder(tmp_path: Path, monkeypatch) -> None:
    namespace = _load_load_data()
    loadData = namespace["loadData"]
    decoy = tmp_path / "線性回歸"
    (decoy / "data").mkdir(parents=True)
    (decoy / NOTEBOOK).write_text("decoy", encoding="utf-8")
    (decoy / "data" / "ex1data1.csv").write_text("decoy", encoding="utf-8")
    opened = tmp_path / "opened"
    (opened / "data").mkdir(parents=True)
    (opened / NOTEBOOK).write_text("opened", encoding="utf-8")
    (opened / "data" / "ex1data1.csv").write_text("opened", encoding="utf-8")
    namespace["__vsc_ipynb_file__"] = str(opened / NOTEBOOK)
    monkeypatch.chdir(tmp_path)

    assert loadData("ex1data1.csv") == "opened"


def test_notebook_outside_vscode_uses_working_directory(tmp_path: Path, monkeypatch) -> None:
    namespace = _load_load_data()
    loadData = namespace["loadData"]
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "ex1data1.csv").write_text("cwd", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert loadData("ex1data1.csv") == "cwd"


def test_uv_output_is_read_as_utf8() -> None:
    script = "import sys; sys.stderr.buffer.write('找不到 D:/小菜園'.encode('utf-8')); sys.exit(1)"
    with pytest.raises(RuntimeError, match="找不到 D:/小菜園"):
        run_uv([sys.executable, "-c", script])
