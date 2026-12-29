"""Preview or create a local code-only colab branch without switching the working tree."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def git(*args, **kwargs):
    return subprocess.check_output(["git", *args], **kwargs).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true", help="Update local branch only")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    if git("branch", "--show-current") != b"main":
        raise SystemExit("Run on main")
    paths = ["src", "scripts", "prompts", "configs", "config/config.yaml", "config/financial_report_sources.yaml", "tests", "pytest.ini", "requirements.txt", "requirements-web.txt", "extension",
             "notebooks/04_github_colab.ipynb", "AGENTS.md", "DECISIONS.md"]
    head = git("rev-parse", "HEAD").decode()
    rows = git("ls-tree", "-r", head, "--", *paths).splitlines()
    for row in rows:
        meta, name = row.decode().split("\t", 1)
        if not meta.startswith("100644 blob ") or not name.endswith(
            (".py", ".yaml", ".html", ".gitkeep", ".ini", ".ipynb", ".md", ".css", ".js", ".txt", ".ps1", ".png", ".json")
        ):
            raise SystemExit(f"Review unexpected file: {name}")
        print(name)
    if git("status", "--porcelain", "--", *paths):
        raise SystemExit("Commit reviewed source changes on main first.")
    if not args.create:
        return
    branch = "refs/heads/colab"
    if branch.encode() in git("worktree", "list", "--porcelain"):
        raise SystemExit("colab is checked out in another worktree")
    parent = git("for-each-ref", "--format=%(objectname)", branch).decode()
    if parent and not git("log", "-1", "--format=%s", parent).startswith(b"Colab snapshot from "):
        raise SystemExit("Existing colab branch is not managed by this script")
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        git("update-index", "--index-info", input=b"\n".join(rows) + b"\n", env=env)
        tree = git("write-tree", env=env).decode()
    if parent and git("rev-parse", parent + "^{tree}").decode() == tree:
        print("Already current")
        return
    parents = ["-p", parent] if parent else []
    commit = git("commit-tree", tree, *parents, "-m", "Colab snapshot from " + head).decode()
    git("update-ref", branch, commit, parent)
    print("Local colab branch:", commit)


if __name__ == "__main__":
    main()
