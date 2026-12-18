"""Unit and integration tests for the ADR 0001 laptop suite installer and promotion pipeline."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RELEASE_DIR = REPO_ROOT / "release"
INSTALL_SH = RELEASE_DIR / "install.sh"
INSTALL_PS1 = RELEASE_DIR / "install.ps1"
SEMVER_TAG = "chatty-suite-1.0.0"


@pytest.fixture(autouse=True)
def _release_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    # The workflow runs the release scripts directly from release/.
    monkeypatch.syspath_prepend(str(RELEASE_DIR))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


# A shebang cannot quote a Python path containing spaces. The shell executes
# the quoted interpreter, which reads the same two lines as a docstring.
_PYTHON_STUB = '''#!/bin/sh
"""exec" "$FAKE_PYTHON" "$0" "$@"
" """'''


class FakeInstallerHarness:
    """Offline test harness exercising release/install.sh with stubbed platform & network tools."""

    def __init__(self, tmp_path: Path, target: str = "macos-arm64") -> None:
        self.tmp_path = tmp_path
        self.home = tmp_path / "home with spaces"
        self.home.mkdir()
        self.tools = tmp_path / "tools"
        self.tools.mkdir()
        self.assets = tmp_path / "assets"
        self.assets.mkdir()

        sources = json.loads((RELEASE_DIR / "sources.json").read_text(encoding="utf-8"))
        self.tag: str = sources["tag"]
        self.python_version = (RELEASE_DIR / ".python-version").read_text(encoding="utf-8").strip()
        self.versions = {name: info["version"] for name, info in sources["projects"].items()}

        self.requirements_bytes = b"chatty==0.4.8\ntext-fetch==0.3.4\nlitkit==0.3.36\n"
        (self.assets / f"{target}.txt").write_bytes(self.requirements_bytes)

        self.manifest = {
            "tag": self.tag,
            "python": self.python_version,
            "projects": {name: {"version": ver} for name, ver in self.versions.items()},
            "platforms": {
                target: {
                    "requirements": {
                        "url": f"https://github.com/lanl/chatty/releases/download/{self.tag}/{target}.txt",
                        "sha256": _sha256(self.requirements_bytes),
                    }
                }
            },
        }
        self.manifest_bytes = json.dumps(self.manifest).encode("utf-8")
        (self.assets / "manifest.json").write_bytes(self.manifest_bytes)
        self.manifest_sha = _sha256(self.manifest_bytes)

        # Build a fake uv archive containing a stub uv binary that provisions a stub venv.
        uv_archive = {
            "macos-arm64": "uv-aarch64-apple-darwin",
            "linux-x86_64": "uv-x86_64-unknown-linux-gnu",
            "linux-arm64": "uv-aarch64-unknown-linux-gnu",
        }[target]
        uv_tar = self.assets / f"{uv_archive}.tar.gz"
        uv_script = f"""{_PYTHON_STUB}
import os, pathlib, sys

args = sys.argv[1:]
# Expected: venv --quiet --no-config --no-project --managed-python --python <ver> <candidate>
candidate = pathlib.Path(args[-1])
python_dir = pathlib.Path(os.environ["UV_PYTHON_INSTALL_DIR"])
python_dir.mkdir(parents=True, exist_ok=True)
(python_dir / "cpython-3.12.12").write_text("managed-python\\n")
bin_dir = candidate / "bin"
bin_dir.mkdir(parents=True, exist_ok=True)

py_script = '''{_PYTHON_STUB}
import os, pathlib, sys

args = sys.argv[1:]
if args and args[0] == "-I":
    args = args[1:]
if args[:2] == ["-m", "ensurepip"]:
    print("fake ensurepip ok")
    sys.exit(0)
if args[:2] == ["-m", "pip"]:
    if "install" in args:
        print("fake pip install verbose line")
        if "--report" in args:
            report_path = pathlib.Path(args[args.index("--report") + 1])
            report_path.write_text('{{"install": [], "pip_version": "25.3"}}')
        bin_dir = pathlib.Path(__file__).resolve().parent
        versions = {json.dumps(self.versions)}
        for name, ver in versions.items():
            cmd = bin_dir / name
            cmd.write_text("#!/bin/sh" + chr(10) + f"echo '{{name}} {{ver}}'" + chr(10))
            cmd.chmod(0o755)
        sys.exit(0)
    if "check" in args:
        print("No broken requirements found.")
        sys.exit(0)
if args[:1] == ["-c"]:
    code = args[1]
    if "os.replace" in code:
        os.replace("next", args[2])
        sys.exit(0)
    if "from torch import tensor" in code:
        sys.exit(0)
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
sys.exit(0)
'''
py_path = bin_dir / "python"
py_path.write_text(py_script)
py_path.chmod(0o755)
print(f"Created virtual environment at {{candidate}}")
"""
        uv_bytes = uv_script.encode("utf-8")
        with tarfile.open(uv_tar, "w:gz") as tf:
            info = tarfile.TarInfo(f"{uv_archive}/uv")
            info.size = len(uv_bytes)
            info.mode = 0o755
            tf.addfile(info, io.BytesIO(uv_bytes))
        self.uv_sha = _sha256(uv_tar.read_bytes())

        # Create a test copy of release/install.sh pinned to our local fake assets.
        orig_script = INSTALL_SH.read_text(encoding="utf-8")
        orig_manifest_sha = (RELEASE_DIR / "manifest.sha256").read_text().split()[0]
        assert orig_script.count(orig_manifest_sha) == 1
        patched = orig_script.replace(orig_manifest_sha, self.manifest_sha)
        patched, count = re.subn(
            rf"(uv_archive={uv_archive}\s+uv_sha=)[0-9a-f]{{64}}",
            rf"\g<1>{self.uv_sha}",
            patched,
        )
        assert count == 1
        self.script = tmp_path / "install.sh"
        _write_executable(self.script, patched)

        self._populate_tools(target)

    def select_release(self, tag: str) -> None:
        """Repin the disposable installer and its mock assets together."""
        script = self.script.read_text(encoding="utf-8")
        self.manifest = json.loads(json.dumps(self.manifest).replace(self.tag, tag))
        self.manifest_bytes = json.dumps(self.manifest).encode()
        (self.assets / "manifest.json").write_bytes(self.manifest_bytes)
        digest = _sha256(self.manifest_bytes)
        script = script.replace(f"tag={self.tag}", f"tag={tag}").replace(self.manifest_sha, digest)
        _write_executable(self.script, script)
        self.tag, self.manifest_sha = tag, digest

    def _populate_tools(self, target: str) -> None:
        # Symlink standard POSIX tools
        for name in (
            "cut",
            "mkdir",
            "rmdir",
            "perl",
            "mktemp",
            "rm",
            "mv",
            "chmod",
            "readlink",
            "cat",
            "tar",
            "gzip",
            "ln",
            "grep",
            "awk",
            "tail",
            "du",
            "ls",
            "tee",
            "dirname",
            "basename",
        ):
            found = shutil.which(name)
            assert found, f"Missing POSIX tool: {name}"
            (self.tools / name).symlink_to(found)

        # Stub uname (configurable via FAKE_UNAME_S / FAKE_UNAME_M)
        _write_executable(
            self.tools / "uname",
            """#!/bin/sh
s="${FAKE_UNAME_S:-Darwin}"
m="${FAKE_UNAME_M:-arm64}"
case "${1:-}" in
    -s) echo "$s" ;;
    -m) echo "$m" ;;
    -sm) echo "$s $m" ;;
    *) echo "$s" ;;
esac
""",
        )
        _write_executable(
            self.tools / "sw_vers",
            '#!/bin/sh\necho "${FAKE_MACOS_VER:-15.2}"\n',
        )
        _write_executable(
            self.tools / "sysctl",
            '#!/bin/sh\necho "${FAKE_PROC_TRANSLATED:-0}"\n',
        )
        _write_executable(
            self.tools / "df",
            """#!/bin/sh
kb="${FAKE_AVAIL_KB:-10485760}"
echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
echo "/dev/disk1 20971520 10485760 $kb 50% /"
""",
        )
        # Each synthetic platform exposes only its own checksum command.
        _write_executable(
            self.tools / ("shasum" if target == "macos-arm64" else "sha256sum"),
            f"""{_PYTHON_STUB}
import hashlib, sys

# Supports: shasum -a 256 -c -
if "-c" in sys.argv:
    ok = True
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        expected, filename = line.split(None, 1)
        actual = hashlib.sha256(open(filename, "rb").read()).hexdigest()
        if actual == expected:
            print(f"{{filename}}: OK")
        else:
            print(f"{{filename}}: FAILED")
            ok = False
    sys.exit(0 if ok else 1)
sys.exit(2)
""",
        )
        _write_executable(
            self.tools / "getconf",
            '#!/bin/sh\necho "${FAKE_LIBC-glibc 2.34}"\n',
        )
        _write_executable(
            self.tools / "curl",
            f"""{_PYTHON_STUB}
import os, pathlib, shutil, sys, time

if gate := os.environ.get("FAKE_CURL_GATE"):
    gate = pathlib.Path(gate)
    (gate / "downloading").touch()
    for _ in range(600):
        if (gate / "continue").exists():
            break
        time.sleep(.05)
    else:
        sys.exit("Timed out waiting for the test download")
if os.environ.get("FAKE_CURL_FAIL") == "1":
    print("curl: (7) Failed to connect", file=sys.stderr)
    sys.exit(7)
args = sys.argv[1:]
out = pathlib.Path(args[args.index("--output") + 1])
url = args[-1]
assets = pathlib.Path({str(self.assets)!r})
name = url.rsplit("/", 1)[1]
src = assets / name
if not src.is_file():
    print(f"curl: (22) 404 Not Found: {{url}}", file=sys.stderr)
    sys.exit(22)
shutil.copyfile(src, out)
""",
        )

    def env(self, **extra: str) -> dict[str, str]:
        base = {
            "HOME": str(self.home),
            "SHELL": "/bin/zsh",
            "PATH": str(self.tools),
            "FAKE_PYTHON": sys.executable,
            "TMPDIR": str(self.tmp_path),
        }
        base.update(extra)
        return base

    def run(
        self,
        *args: str,
        env: dict[str, str] | None = None,
        script: Path | None = None,
        via_sh_c: bool = False,
        umask: int = -1,
    ) -> subprocess.CompletedProcess[str]:
        target_script = script or self.script
        if via_sh_c:
            cmd = ["/bin/sh", "-c", target_script.read_text(encoding="utf-8"), "sh", *args]
        else:
            cmd = ["/bin/sh", str(target_script), *args]
        return subprocess.run(
            cmd,
            cwd=self.tmp_path,
            env=env if env is not None else self.env(),
            umask=umask,
            capture_output=True,
            text=True,
        )


@pytest.fixture
def harness(tmp_path: Path) -> FakeInstallerHarness:
    return FakeInstallerHarness(tmp_path)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_installer_harness_with_spaces_in_python_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    interpreter = tmp_path / "test python"
    interpreter.symlink_to(sys.executable)
    monkeypatch.setattr(sys, "executable", str(interpreter))
    result = FakeInstallerHarness(tmp_path).run()
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
@pytest.mark.parametrize(
    ("target", "machine"), [("linux-x86_64", "x86_64"), ("linux-arm64", "aarch64")]
)
def test_linux_bootstrap_and_verified_lock(tmp_path: Path, target: str, machine: str) -> None:
    suite = FakeInstallerHarness(tmp_path, target)
    env = suite.env(FAKE_UNAME_S="Linux", FAKE_UNAME_M=machine, SHELL="/bin/bash")
    root = suite.home / ".local/share/chatty-suite"
    suite.run(env=env).check_returncode()
    active = (root / "current").resolve(strict=True)
    assert (
        subprocess.check_output([active / "chatty", "--version"], text=True).strip()
        == f"chatty {suite.versions['chatty']}"
    )
    suite.run(env=env).check_returncode()
    assert (root / "current").resolve(strict=True) == active
    (suite.assets / f"{target}.txt").write_bytes(b"tampered")
    result = suite.run(env=env)
    assert result.returncode and "requirements.txt: FAILED" in result.stderr
    assert (root / "current").resolve(strict=True) == active
    suite.run("--uninstall", env=env).check_returncode()
    assert not root.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
@pytest.mark.parametrize(
    ("machine", "libc", "error"),
    [
        ("i686", "glibc 2.39", "architecture"),
        ("x86_64", "glibc 2.33", "glibc 2.34"),
        ("aarch64", "", "glibc 2.34"),
    ],
)
def test_unsupported_linux_fails_before_install(
    harness: FakeInstallerHarness, machine: str, libc: str, error: str
) -> None:
    result = harness.run(
        env=harness.env(FAKE_UNAME_S="Linux", FAKE_UNAME_M=machine, FAKE_LIBC=libc)
    )
    assert result.returncode and error in result.stderr
    assert not (harness.home / ".local/share/chatty-suite").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_linux_preserves_links_to_macos_legacy_home(harness: FakeInstallerHarness) -> None:
    link = harness.home / ".local/bin/chatty"
    link.parent.mkdir(parents=True)
    destination = harness.home / "Library/Application Support/ChattySuite/bin/chatty"
    link.symlink_to(destination)
    result = harness.run(env=harness.env(FAKE_UNAME_S="Linux", FAKE_UNAME_M="x86_64"))
    assert result.returncode and "already exists" in result.stderr
    assert link.readlink() == destination


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
@pytest.mark.parametrize(
    ("target", "system", "arch"),
    [
        ("macos-arm64", "Darwin", "arm64"),
        ("linux-arm64", "Linux", "aarch64"),
    ],
)
def test_uninstall_modern_suite_at_legacy_path(
    tmp_path: Path, target: str, system: str, arch: str
) -> None:
    suite = FakeInstallerHarness(tmp_path, target)
    env = suite.env(FAKE_UNAME_S=system, FAKE_UNAME_M=arch)
    prefix = suite.home / "Library/Application Support/ChattySuite"
    suite.run("--prefix", str(prefix), env=env).check_returncode()
    assert (prefix / "current").is_symlink()
    suite.run("--prefix", str(prefix), "--uninstall", env=env).check_returncode()
    assert not prefix.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_lock_error_identifies_filesystem_failure(harness: FakeInstallerHarness) -> None:
    perl = harness.tools / "perl"
    binary = perl.resolve()
    perl.unlink()
    _write_executable(perl, f'#!/bin/sh\nexec "{binary}" -e "close STDIN;" "$@"\n')
    result = harness.run()
    assert result.returncode and "Cannot lock suite home" in result.stderr
    assert "operation is in progress" not in result.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_nfs_preserves_existing_coordination_directory(tmp_path: Path) -> None:
    suite = FakeInstallerHarness(tmp_path, "linux-x86_64")
    _write_executable(suite.tools / "stat", "#!/bin/sh\necho nfs\n")
    env = suite.env(FAKE_UNAME_S="Linux", FAKE_UNAME_M="x86_64")
    prefix = tmp_path / "shared"
    guard = prefix / ".chatty-suite-coordination"
    guard.mkdir(parents=True, mode=0o700)
    personal = guard / "personal.txt"
    personal.write_text("preserve")
    lock = guard / "lifecycle"
    for action in ("--clean", "--uninstall"):
        suite.run("--prefix", str(prefix), action, env=env).check_returncode()
        assert not lock.exists()
    lock.write_text("unrelated lock data")
    lock.chmod(0o600)
    for command in ([], ["--clean"], ["--uninstall"]):
        result = suite.run("--prefix", str(prefix), *command, env=env)
        assert result.returncode and "Unrecognized suite lock file" in result.stderr, result
        assert lock.read_text() == "unrelated lock data"
    assert personal.read_text() == "preserve"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_nfs_lifecycle_interruption_and_reinstall(tmp_path: Path) -> None:
    suite = FakeInstallerHarness(tmp_path, "linux-x86_64")
    mounted = os.environ.get("CHATTY_TEST_NFS_MOUNT")
    if mounted:
        root = Path(mounted) / "shared prefix"
        alias = Path(os.environ["CHATTY_TEST_NFS_ALIAS"]) / root.name
        stat_tool = shutil.which("stat")
        assert stat_tool
        (suite.tools / "stat").symlink_to(stat_tool)
        assert subprocess.check_output(
            [stat_tool, "-f", "-c", "%T", mounted], text=True
        ).strip() in {"nfs", "nfs4"}
    else:
        root = tmp_path / "shared prefix"
        other_mount = tmp_path / "other mount"
        other_mount.symlink_to(tmp_path, target_is_directory=True)
        alias = other_mount / root.name
        _write_executable(suite.tools / "stat", "#!/bin/sh\necho nfs\n")
    root.mkdir()
    (root / "personal.txt").write_text("preserve")
    env = suite.env(FAKE_UNAME_S="Linux", FAKE_UNAME_M="x86_64", SHELL="/bin/bash")
    with subprocess.Popen(
        ["/bin/sh", str(suite.script), "--prefix", str(root)],
        env={**env, "FAKE_CURL_GATE": str(tmp_path)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as first:
        try:
            deadline = time.monotonic() + 20
            while not (tmp_path / "downloading").exists():
                assert first.poll() is None and time.monotonic() < deadline
                time.sleep(0.05)
            lock = root / ".chatty-suite-coordination/lifecycle"
            original = lock.stat()
            assert stat.S_IMODE(original.st_mode) == 0o600
            for command in ([], ["--clean"], ["--uninstall"]):
                busy = suite.run("--prefix", str(alias), *command, env=env)
                assert busy.returncode and "operation is in progress" in busy.stderr, busy
        finally:
            if first.poll() is None:
                os.killpg(first.pid, signal.SIGKILL)
            first.communicate(timeout=10)
    for prefix, command in (
        (root, []),
        (alias, []),
        (root, ["--clean"]),
        (root, ["--uninstall"]),
        (alias, []),
        (root, ["--uninstall"]),
    ):
        suite.run("--prefix", str(prefix), *command, env=env).check_returncode()
        if prefix == root and not command:
            copied = tmp_path / "backup"
            shutil.copytree(root, copied, symlinks=True)
            rc = suite.home / ".bashrc"
            original_rc = rc.read_bytes()
            suite.run("--prefix", str(copied), "--uninstall", env=env).check_returncode()
            assert rc.read_bytes() == original_rc
        for name in ("chatty", "litkit", "text-fetch"):
            link = suite.home / ".local/bin" / name
            assert link.is_symlink() == (command != ["--uninstall"])
        assert lock.stat().st_ino == original.st_ino
    assert (root / "personal.txt").read_text() == "preserve"
    assert {p.name for p in root.iterdir()} == {"personal.txt", ".chatty-suite-coordination"}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_fresh_install_xdg_layout_and_summary(harness: FakeInstallerHarness) -> None:
    res = harness.run(umask=0o022)
    assert res.returncode == 0, res.stderr

    # 5 structured progress steps + actionable summary
    for step in ("[1/5]", "[2/5]", "[3/5]", "[4/5]", "[5/5]"):
        assert step in res.stdout, res.stdout
    assert f"chatty {harness.versions['chatty']}" in res.stdout
    assert f"text-fetch {harness.versions['text-fetch']}" in res.stdout
    assert f"litkit {harness.versions['litkit']}" in res.stdout
    assert 'export PATH="$HOME/.local/bin:$PATH"' in res.stdout
    assert "  chatty corpus create demo --example" in res.stdout
    assert """  chatty retrieve '"Black Beauties"' --corpus demo --mode exact""" in res.stdout
    assert "sources/gosling-los-alamos-excerpt.pdf" in res.stdout
    assert "physical page 26" in res.stdout
    assert f"blob/{harness.tag}/docs/laptop-quickstart.md" in res.stdout
    assert "--install-agent-guides" not in res.stdout
    # Verbose pip/shasum output goes to install.log, not stdout
    assert "fake pip install verbose line" not in res.stdout

    root = harness.home / ".local/share/chatty-suite"
    bin_dir = harness.home / ".local/bin"
    assert (root / "python/cpython-3.12.12").is_file()
    assert (root / "install.log").is_file()
    log_text = (root / "install.log").read_text()
    assert "fake pip install verbose line" in log_text
    assert "manifest.json: OK" in log_text

    # Atomic relative current symlink and individual command symlinks in ~/.local/bin
    current_target = os.readlink(root / "current")
    assert current_target.startswith("runtimes/suite.") and current_target.endswith("/commands")
    for cmd in ("chatty", "text-fetch", "litkit"):
        link = bin_dir / cmd
        assert link.is_symlink()
        assert os.readlink(link) == str(root / "current" / cmd)
        out = subprocess.check_output([str(link), "--version"], text=True).strip()
        assert out == f"{cmd} {harness.versions[cmd]}"

    # Shell files and command directory follow the caller's mask.
    assert not (harness.home / ".bash_profile").exists()
    assert not (harness.home / ".bashrc").exists()
    assert not (harness.home / ".config/fish/conf.d/chatty-suite.fish").exists()
    zshrc = harness.home / ".zshrc"
    assert zshrc.is_file()
    assert stat.S_IMODE(zshrc.stat().st_mode) == 0o644
    assert stat.S_IMODE(bin_dir.stat().st_mode) == 0o755
    assert "$HOME/.local/bin" in zshrc.read_text()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_install_preserves_private_shell_permissions(harness: FakeInstallerHarness) -> None:
    # Create private files, then upgrade with a less restrictive mask.
    for mask in (0o077, 0o022):
        harness.run(umask=mask).check_returncode()
        assert stat.S_IMODE((harness.home / ".zshrc").stat().st_mode) == 0o600
        assert stat.S_IMODE((harness.home / ".local/bin").stat().st_mode) == 0o700


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_installer_offers_and_exports_only_missing_agent_guides(
    harness: FakeInstallerHarness,
) -> None:
    claude = harness.home / "Claude settings"
    claude.mkdir()
    _write_executable(harness.tools / "codex", "#!/bin/sh\nexit 1\n")
    env = harness.env(CLAUDE_CONFIG_DIR=str(claude.relative_to(harness.tmp_path)))
    claude_guide = claude / "skills/chatty-corpus/SKILL.md"
    shared_guide = harness.home / ".agents/skills/chatty-corpus/SKILL.md"
    offer = harness.run(env=env)
    offer.check_returncode()
    assert "--install-agent-guides" in offer.stdout
    for guide in (claude_guide, shared_guide):
        assert str(guide) in offer.stdout and not guide.parent.exists()

    # Keep a user's copy and export from the selected runtime, even before PATH activation.
    shared_guide.parent.mkdir(parents=True)
    shared_guide.write_text("my edits")
    active = (harness.home / ".local/share/chatty-suite/current").resolve()
    _write_executable(
        active / "chatty",
        f'#!/bin/sh\ncase "$1" in\n'
        f'  --version) echo "chatty {harness.versions["chatty"]}";;\n'
        '  skill) echo "guide from the installed wheel";;\n  *) exit 1;;\nesac\n',
    )
    harness.run("--install-agent-guides", env=env).check_returncode()
    assert shared_guide.read_text() == "my edits"
    assert claude_guide.read_text() == "guide from the installed wheel\n"
    assert list(claude_guide.parent.iterdir()) == [claude_guide]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_uninstall_preserves_shared_prefix_and_unowned_entries(
    harness: FakeInstallerHarness,
) -> None:
    prefix = harness.tmp_path / "research tools"
    other = prefix / "runtimes/suite.other/notes"
    other.parent.mkdir(parents=True)
    other.write_text("research data")
    sibling = prefix / "workspace.txt"
    sibling.write_text("personal workspace")
    opts = ("--prefix", str(prefix))
    harness.run("--uninstall", *opts).check_returncode()
    assert other.read_text() == "research data"
    harness.run(*opts).check_returncode()
    harness.run("--clean", *opts).check_returncode()
    harness.run("--uninstall", *opts).check_returncode()
    assert other.read_text() == "research data"
    assert sibling.read_text() == "personal workspace"
    assert {p.name for p in prefix.iterdir()} == {"workspace.txt", "runtimes"}
    assert list(other.parents[1].iterdir()) == [other.parent]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
@pytest.mark.parametrize("upgrade", [False, True])
def test_semver_installer_lifecycle(harness: FakeInstallerHarness, upgrade: bool) -> None:
    root = harness.home / ".local/share/chatty-suite"
    profile = harness.home / ".zshrc"
    profile.write_text("# personal settings\n")
    if upgrade:
        harness.select_release("laptop-2026.12.6")
        harness.run().check_returncode()
        before = profile.read_bytes()
        assert b"# Chatty laptop suite commands" in before
    harness.select_release(SEMVER_TAG)
    harness.run().check_returncode()
    if upgrade:
        assert profile.read_bytes() == before
    assert f"Suite tag: {SEMVER_TAG}" in harness.run("--status").stdout
    assert (
        (root / "install.log").read_text().startswith(f"=== Chatty Suite {SEMVER_TAG} install ===")
    )
    harness.run("--clean").check_returncode()
    harness.run("--uninstall").check_returncode()
    assert not root.exists()
    assert profile.read_text() == "# personal settings\n"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_uninstall_keeps_unrelated_log_with_suite_text(harness: FakeInstallerHarness) -> None:
    harness.run().check_returncode()
    log = harness.home / ".local/share/chatty-suite/install.log"
    text = "user log\n=== Chatty Suite laptop-2026.12.6 install ===\n"
    log.write_text(text)
    harness.run("--uninstall").check_returncode()
    assert log.read_text() == text


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_overlapping_lifecycle_commands_preserve_install(harness: FakeInstallerHarness) -> None:
    gate = harness.tmp_path
    with subprocess.Popen(
        ["/bin/sh", str(harness.script)],
        env=harness.env(FAKE_CURL_GATE=str(gate)),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as installing:
        try:
            deadline = time.monotonic() + 15
            while not (gate / "downloading").exists():
                assert installing.poll() is None and time.monotonic() < deadline
                time.sleep(0.05)
            for args in (("--clean",), ("--uninstall",), ()):
                busy = harness.run(*args)
                assert busy.returncode and "operation is in progress" in busy.stderr, busy
        finally:
            (gate / "continue").touch()
        _, errors = installing.communicate(timeout=30)
        assert installing.returncode == 0, errors
    assert "installed" in harness.run("--status").stdout
    harness.run("--clean").check_returncode()
    harness.run("--uninstall").check_returncode()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_fish_settings_survive_reinstall_and_uninstall(harness: FakeInstallerHarness) -> None:
    fish = harness.home / ".config/fish/conf.d/chatty-suite.fish"
    fish.parent.mkdir(parents=True)
    before = "set -gx LITKIT_FORCE_DEVICE cpu\n"
    after = "# my other settings\n"
    fish.write_text(before)
    harness.run().check_returncode()
    with fish.open("a") as stream:
        stream.write(after)
    installed = fish.read_text()
    assert installed.startswith(before) and installed.endswith(after)
    harness.run().check_returncode()
    assert fish.read_text() == installed
    harness.run("--uninstall").check_returncode()
    assert fish.read_text() == before + after


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_overrides_prefix_bin_dir_and_no_modify_path(harness: FakeInstallerHarness) -> None:
    custom_root = harness.tmp_path / "custom suite"
    custom_bin = harness.tmp_path / "custom bin"
    res = harness.run(
        "--prefix",
        str(custom_root),
        "--bin-dir",
        str(custom_bin),
        "--no-modify-path",
    )
    assert res.returncode == 0, res.stderr
    assert (custom_root / "current").is_symlink()
    assert (custom_bin / "chatty").is_symlink()
    assert os.readlink(custom_bin / "chatty") == str(custom_root / "current/chatty")
    assert not (harness.home / ".zshrc").exists()
    assert "Not modified (--no-modify-path)" in res.stdout
    assert f'export PATH="{custom_bin}:$PATH"' in res.stdout
    assert "open a new terminal" not in res.stdout.lower()

    # CHATTY_SUITE_HOME override works without CLI flags
    env_root = harness.tmp_path / "env-suite"
    env_bin = harness.tmp_path / "env-bin"
    res2 = harness.run(
        env=harness.env(CHATTY_SUITE_HOME=str(env_root), CHATTY_SUITE_BIN_DIR=str(env_bin)),
    )
    assert res2.returncode == 0, res2.stderr
    assert (env_root / "current").is_symlink()
    assert (env_bin / "litkit").is_symlink()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_symlink_collision_guards(harness: FakeInstallerHarness) -> None:
    root = harness.home / ".local/share/chatty-suite"
    bin_dir = harness.home / ".local/bin"
    bin_dir.mkdir(parents=True)

    # 1. Unrelated regular file in ~/.local/bin
    user_chatty = bin_dir / "chatty"
    user_chatty.write_text("#!/bin/sh\necho custom\n")
    res = harness.run()
    assert res.returncode != 0
    assert "already exists" in res.stderr
    assert not user_chatty.is_symlink() and "custom" in user_chatty.read_text()
    assert not (root / "runtimes").exists()
    user_chatty.unlink()

    # 2. Unrelated symlink in ~/.local/bin
    other = harness.tmp_path / "other-litkit"
    other.write_text("other")
    user_litkit = bin_dir / "litkit"
    user_litkit.symlink_to(other)
    res2 = harness.run()
    assert res2.returncode != 0
    assert "already exists" in res2.stderr
    assert user_litkit.is_symlink() and os.readlink(user_litkit) == str(other)
    assert not (root / "runtimes").exists()
    user_litkit.unlink()

    # 3. Unrelated file at $root/current
    root.mkdir(parents=True)
    (root / "current").write_text("do not overwrite")
    res3 = harness.run()
    assert res3.returncode != 0
    assert "already exists" in res3.stderr
    assert (root / "current").read_text() == "do not overwrite"
    assert not (root / "runtimes").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_legacy_application_support_migration(harness: FakeInstallerHarness) -> None:
    legacy_root = harness.home / "Library/Application Support/ChattySuite"
    legacy_rt = legacy_root / "runtimes/suite.legacy01"
    (legacy_rt / "commands").mkdir(parents=True)
    (legacy_rt / "pip-report.json").write_text("{}")
    (legacy_rt / "manifest.sha256").write_text("a" * 64)
    (legacy_root / "bin").symlink_to(legacy_rt / "commands")

    legacy_block = (
        "\n# Chatty laptop suite commands\n"
        'case ":$PATH:" in\n'
        '    *":$HOME/Library/Application Support/ChattySuite/bin:"*) ;;\n'
        '    *) export PATH="$HOME/Library/Application Support/ChattySuite/bin:$PATH" ;;\n'
        "esac\n"
    )
    for rc_name in (".zshrc", ".bash_login", ".bashrc"):
        (harness.home / rc_name).write_text(f"# user line in {rc_name}\n" + legacy_block)

    res = harness.run()
    assert res.returncode == 0, res.stderr
    assert "Migrated:" in res.stdout
    assert not legacy_root.exists(), "Legacy Application Support directory should be removed"

    for rc_name in (".zshrc", ".bash_login", ".bashrc"):
        text = (harness.home / rc_name).read_text()
        assert f"# user line in {rc_name}" in text
        assert "Application Support/ChattySuite" not in text
        assert "$HOME/.local/bin" in text


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_auto_pruning_and_clean_helper(harness: FakeInstallerHarness) -> None:
    root = harness.home / ".local/share/chatty-suite"
    runtimes = root / "runtimes"
    runtimes.mkdir(parents=True)
    for idx, name in enumerate(("suite.older001", "suite.older002", "suite.older003")):
        d = runtimes / name
        d.mkdir()
        (d / ".chatty-suite-runtime").touch()
        (d / "dummy").write_bytes(b"x" * 4096)
        # Ensure deterministic increasing mtimes
        os.utime(d, (1700000000 + idx * 10, 1700000000 + idx * 10))

    res = harness.run()
    assert res.returncode == 0, res.stderr
    assert "Pruned:    Removed 2 older runtime(s)" in res.stdout
    remaining = sorted(p.name for p in runtimes.glob("suite.*"))
    assert len(remaining) == 2, remaining
    assert "suite.older003" in remaining  # Most recent previous runtime retained

    clean = harness.run("--clean")
    assert clean.returncode == 0, clean.stderr
    assert "Removed 1 inactive runtime(s)" in clean.stdout
    remaining_after_clean = list(runtimes.glob("suite.*"))
    assert len(remaining_after_clean) == 1
    assert remaining_after_clean[0].resolve() == (root / "current").resolve().parent

    # Second --clean is a clean no-op
    clean2 = harness.run("clean")
    assert clean2.returncode == 0
    assert "No inactive runtimes to remove." in clean2.stdout


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_status_and_uninstall_lifecycle(harness: FakeInstallerHarness) -> None:
    # Symlinked .zshrc (dotfiles manager style) + fish config + user config/workspace
    dotfiles = harness.tmp_path / "dotfiles"
    dotfiles.mkdir()
    real_zshrc = dotfiles / "zshrc"
    real_zshrc.write_text("# my custom zshrc\n")
    (harness.home / ".zshrc").symlink_to(real_zshrc)
    (harness.home / ".config/fish").mkdir(parents=True)
    user_cfg = harness.home / ".config/chatty/config.toml"
    user_cfg.parent.mkdir(parents=True)
    user_cfg.write_text('model = "gpt-4.1"\n')
    user_ws = harness.home / "Chatty/workspace/notes.txt"
    user_ws.parent.mkdir(parents=True)
    user_ws.write_text("important research\n")

    assert harness.run().returncode == 0
    bin_dir = harness.home / ".local/bin"
    unrelated_cmd = bin_dir / "my-tool"
    unrelated_cmd.write_text("#!/bin/sh\necho hi\n")

    status = harness.run("--status")
    assert status.returncode == 0, status.stderr
    assert "Status:    installed" in status.stdout
    assert f"Suite tag: {harness.tag}" in status.stdout
    assert f"chatty {harness.versions['chatty']} (linked)" in status.stdout
    assert "Disk use:" in status.stdout

    # Uninstall via `/bin/sh -c "$installer" sh --uninstall` (the README invocation)
    uninstall = harness.run("--uninstall", via_sh_c=True)
    assert uninstall.returncode == 0, uninstall.stderr
    assert "Uninstalled Chatty Suite." in uninstall.stdout
    assert "Preserved user configuration" in uninstall.stdout

    assert not (harness.home / ".local/share/chatty-suite").exists()
    for cmd in ("chatty", "text-fetch", "litkit"):
        assert not (bin_dir / cmd).exists() and not (bin_dir / cmd).is_symlink()
    assert unrelated_cmd.read_text() == "#!/bin/sh\necho hi\n"
    # Symlinked .zshrc stayed a symlink, managed block stripped, user content intact
    assert (harness.home / ".zshrc").is_symlink()
    assert real_zshrc.read_text() == "# my custom zshrc\n"
    assert not (harness.home / ".config/fish/conf.d/chatty-suite.fish").exists()
    # User config and workspace untouched
    assert user_cfg.read_text() == 'model = "gpt-4.1"\n'
    assert user_ws.read_text() == "important research\n"

    status_after = harness.run("status")
    assert status_after.returncode == 0
    assert "Status:    not installed" in status_after.stdout


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_shell_hygiene_path_already_set_and_fish(harness: FakeInstallerHarness) -> None:
    bin_dir = harness.home / ".local/bin"
    # When ~/.local/bin is already on PATH, skip rc edits completely.
    env_with_bin = harness.env(PATH=f"{bin_dir}:{harness.tools}")
    res = harness.run(env=env_with_bin)
    assert res.returncode == 0, res.stderr
    assert "already on your PATH" in res.stdout
    assert not (harness.home / ".zshrc").exists()

    # When ~/.config/fish exists and ~/.local/bin is NOT on PATH, fish conf.d is written.
    (harness.home / ".config/fish").mkdir(parents=True)
    res2 = harness.run()
    assert res2.returncode == 0, res2.stderr
    fish_conf = harness.home / ".config/fish/conf.d/chatty-suite.fish"
    assert fish_conf.is_file()
    assert 'set -gx PATH "$HOME/.local/bin" $PATH' in fish_conf.read_text()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_verbose_and_failure_log_tail(harness: FakeInstallerHarness) -> None:
    res = harness.run("--verbose")
    assert res.returncode == 0, res.stderr
    assert "fake pip install verbose line" in res.stdout
    assert "manifest.json: OK" in res.stdout

    # Now tamper with manifest_sha -> failure must dump tail of install.log to stderr
    bad_script = harness.tmp_path / "bad_install.sh"
    _write_executable(
        bad_script,
        harness.script.read_text(encoding="utf-8").replace(harness.manifest_sha, "0" * 64),
    )
    failed = harness.run(script=bad_script)
    assert failed.returncode != 0
    assert "manifest.json: FAILED" in failed.stderr
    assert "Last 30 lines of install log" in failed.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX installer test")
def test_preflight_rosetta_disk_space_and_download_hint(harness: FakeInstallerHarness) -> None:
    # 1. Explicit Rosetta detection
    rosetta = harness.run(env=harness.env(FAKE_UNAME_M="x86_64", FAKE_PROC_TRANSLATED="1"))
    assert rosetta.returncode != 0
    assert "Rosetta 2" in rosetta.stderr
    assert "arch -arm64" in rosetta.stderr

    # 2. Low free disk space (~1 GB < 3 GB minimum)
    low_disk = harness.run(env=harness.env(FAKE_AVAIL_KB="1048576"))
    assert low_disk.returncode != 0
    assert "Insufficient free disk space" in low_disk.stderr

    # 3. Download failure prints HTTPS_PROXY / CURL_CA_BUNDLE hint
    net_fail = harness.run(env=harness.env(FAKE_CURL_FAIL="1"))
    assert net_fail.returncode != 0
    assert "HTTPS_PROXY" in net_fail.stderr
    assert "CURL_CA_BUNDLE" in net_fail.stderr


@pytest.mark.parametrize("tag", ["suite-1.0.0", "chatty-suite-01.0.0", "chatty-suite-1.0"])
def test_reject_invalid_release_tags(tag: str) -> None:
    version = _load_release_module("suite_version")
    with pytest.raises(ValueError, match="Invalid Chatty Suite tag"):
        version.suite_version(tag)


def test_manifest_identity_must_match_the_tag() -> None:
    version = _load_release_module("suite_version")
    for invalid in (
        {"tag": SEMVER_TAG},
        {"tag": SEMVER_TAG, "version": "1.0.1"},
        {"tag": "chatty-suite-2.0.0", "version": "1.0.0"},
    ):
        with pytest.raises(ValueError, match="Manifest version mismatch"):
            version.check_manifest_version(invalid, SEMVER_TAG)


@pytest.mark.parametrize("tag", ["laptop-2026.12.6", SEMVER_TAG])
def test_promote_checks_published_installer_digests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tag: str
) -> None:
    spec = importlib.util.spec_from_file_location("release_promote", RELEASE_DIR / "promote.py")
    assert spec and spec.loader
    promote_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(promote_mod)

    sources = json.loads((RELEASE_DIR / "sources.json").read_text(encoding="utf-8"))
    sources["tag"] = tag
    sources["upgrade_from"]["tag"] = "laptop-2026.12.6" if tag == SEMVER_TAG else "laptop-2026.12.5"
    repo = "lanl/chatty"
    run_id = "123456"
    sha = "a" * 40
    base = f"https://github.com/{repo}/releases/download/{tag}"
    previous_platforms: dict[str, Any] = {"macos-arm64": {}, "windows-x64": {}}
    if tag == SEMVER_TAG:
        previous_platforms.update({"linux-x86_64": {}, "linux-arm64": {}})
    prior = json.dumps({"platforms": previous_platforms}).encode()
    sources["upgrade_from"]["manifest_sha256"] = _sha256(prior)

    manifest: dict[str, Any] = {
        "tag": tag,
        "python": "3.12.12",
        "projects": {
            name: {
                **info,
                "url": f"{base}/{name.replace('-', '_')}-{info['version']}-py3-none-any.whl",
                "sha256": _sha256(f"wheel-{name}".encode()),
            }
            for name, info in sources["projects"].items()
        },
        "platforms": {
            target: {
                "requirements": {
                    "url": f"{base}/{target}.txt",
                    "sha256": _sha256(f"req-{target}".encode()),
                },
                "packages": {
                    name: {"version": info["version"]} for name, info in sources["projects"].items()
                },
            }
            for target in ("macos-arm64", "windows-x64", "linux-x86_64", "linux-arm64")
        },
        "system_python": {
            "python": "3.14.4",
            "platforms": {
                target: {
                    "requirements": {
                        "url": f"{base}/{target}-cp314.txt",
                        "sha256": _sha256(f"req-{target}-cp314".encode()),
                    },
                    "packages": {
                        name: {"version": info["version"]}
                        for name, info in sources["projects"].items()
                    },
                }
                for target in ("linux-x86_64", "linux-arm64")
            },
        },
    }
    if tag == SEMVER_TAG:
        manifest["version"] = "1.0.0"
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    manifest_sha = _sha256(manifest_bytes)

    # Stage a temporary release dir so promote.py reads our matching manifest.sha256 & installers
    fake_release_dir = tmp_path / "release"
    fake_release_dir.mkdir()
    (fake_release_dir / "sources.json").write_text(json.dumps(sources), encoding="utf-8")
    (fake_release_dir / "manifest.sha256").write_text(f"{manifest_sha}  manifest.json\n")
    shutil.copyfile(INSTALL_SH, fake_release_dir / "install.sh")
    shutil.copyfile(INSTALL_PS1, fake_release_dir / "install.ps1")

    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    evidence_digests: dict[str, str] = {}
    for target in manifest["platforms"]:
        first_linux = target not in previous_platforms
        rec = {
            "run": f"https://github.com/{repo}/actions/runs/{run_id}",
            "workflow_revision": sha,
            "platform": target,
            "manifest_sha256": manifest_sha,
            "packages": manifest["platforms"][target]["packages"],
            "requirements_sha256": manifest["platforms"][target]["requirements"]["sha256"],
            "runtime": {"mcp_stdio": "passed"},
            "upgrade": {
                "baseline": "first-platform fixture" if first_linux else "published release",
                "from": None if first_linux else sources["upgrade_from"]["tag"],
                "from_manifest_sha256": None
                if first_linux
                else sources["upgrade_from"]["manifest_sha256"],
                "retrieved_before_and_after": True,
                "ivfpq_retrieval": "passed",
                "named_corpora": "passed",
            },
        }
        p = evidence_dir / f"{target}.evidence.json"
        p.write_text(json.dumps(rec), encoding="utf-8")
        evidence_digests[p.name] = _sha256(p.read_bytes())
    for target, lock in manifest["system_python"]["platforms"].items():
        rec = {
            "run": f"https://github.com/{repo}/actions/runs/{run_id}",
            "workflow_revision": sha,
            "platform": target,
            "lock": f"{target}-cp314",
            "python": "3.14.4",
            "manifest_sha256": manifest_sha,
            "packages": lock["packages"],
            "requirements_sha256": lock["requirements"]["sha256"],
            "offline_example": "passed",
            "runtime": {"mcp_stdio": "passed"},
        }
        p = evidence_dir / f"{target}-cp314.evidence.json"
        p.write_text(json.dumps(rec), encoding="utf-8")
        evidence_digests[p.name] = _sha256(p.read_bytes())

    def build_assets(*, include_installers: bool, tamper_sh: bool = False) -> list[dict[str, str]]:
        assets_map: dict[str, str] = {"manifest.json": manifest_sha}
        for proj in manifest["projects"].values():
            assets_map[proj["url"].rsplit("/", 1)[1]] = proj["sha256"]
        for plat in [
            *manifest["platforms"].values(),
            *manifest["system_python"]["platforms"].values(),
        ]:
            assets_map[plat["requirements"]["url"].rsplit("/", 1)[1]] = plat["requirements"][
                "sha256"
            ]
        if include_installers:
            sh_digest = "0" * 64 if tamper_sh else _sha256(INSTALL_SH.read_bytes())
            assets_map["install.sh"] = sh_digest
            assets_map["install.ps1"] = _sha256(INSTALL_PS1.read_bytes())
        return [{"name": k, "digest": f"sha256:{v}"} for k, v in assets_map.items()]

    monkeypatch.setattr(promote_mod, "HERE", fake_release_dir)
    monkeypatch.setenv("GITHUB_REPOSITORY", repo)
    monkeypatch.setenv("GITHUB_SHA", sha)
    monkeypatch.setenv("GITHUB_RUN_ID", run_id)

    monkeypatch.setattr(
        promote_mod,
        "urlopen",
        lambda url, **_kw: io.BytesIO(manifest_bytes if url == f"{base}/manifest.json" else prior),
    )

    # Case 1: Missing install.sh / install.ps1 assets must be rejected
    monkeypatch.setattr(
        promote_mod.subprocess,
        "check_output",
        lambda *_a, **_kw: json.dumps(
            {
                "isDraft": False,
                "isPrerelease": True,
                "body": "Notes",
                "assets": build_assets(include_installers=False),
            }
        ).encode(),
    )
    with pytest.raises(ValueError, match="install.sh"):
        promote_mod.promote(evidence_dir)

    # Case 2: Tampered install.sh asset digest must be rejected
    monkeypatch.setattr(
        promote_mod.subprocess,
        "check_output",
        lambda *_a, **_kw: json.dumps(
            {
                "isDraft": False,
                "isPrerelease": True,
                "body": "Notes",
                "assets": build_assets(include_installers=True, tamper_sh=True),
            }
        ).encode(),
    )
    with pytest.raises(ValueError, match="install.sh"):
        promote_mod.promote(evidence_dir)

    # Case 2b: A system-Python lock missing from the public release must be rejected
    monkeypatch.setattr(
        promote_mod.subprocess,
        "check_output",
        lambda *_a, **_kw: json.dumps(
            {
                "isDraft": False,
                "isPrerelease": True,
                "body": "Notes",
                "assets": [
                    asset
                    for asset in build_assets(include_installers=True)
                    if asset["name"] != "linux-arm64-cp314.txt"
                ],
            }
        ).encode(),
    )
    with pytest.raises(ValueError, match="linux-arm64-cp314.txt"):
        promote_mod.promote(evidence_dir)

    # Case 3: Matching install.sh & install.ps1 assets succeed end-to-end
    view_calls = 0
    latest_tag = tag
    tag_revision = sources["projects"]["chatty"]["revision"]

    def fake_check_output(cmd: list[str], **_kw: object) -> bytes:
        nonlocal view_calls
        if cmd[:2] == ["gh", "api"]:
            if f"repos/{repo}/commits/refs/tags/{tag}" in cmd:
                return json.dumps({"sha": tag_revision}).encode()
            assert f"repos/{repo}/releases/latest" in cmd
            return json.dumps({"tag_name": latest_tag}).encode()
        view_calls += 1
        assets = build_assets(include_installers=True)
        if view_calls == 2:
            assets.extend({"name": k, "digest": f"sha256:{v}"} for k, v in evidence_digests.items())
        return json.dumps(
            {"isDraft": False, "isPrerelease": True, "body": "Notes", "assets": assets}
        ).encode()

    run_calls: list[list[str]] = []
    monkeypatch.setattr(promote_mod.subprocess, "check_output", fake_check_output)

    def capture_run(cmd: list[str], **_kw: object) -> None:
        run_calls.append(list(cmd))
        if "edit" in cmd:
            notes = Path(cmd[cmd.index("--notes-file") + 1]).read_text(encoding="utf-8")
            assert re.search(r"Released \d{4}-\d{2}-\d{2}", notes)
            for name, project in sources["projects"].items():
                assert f"{name} {project['version']}".lower() in notes.lower()

    monkeypatch.setattr(promote_mod.subprocess, "run", capture_run)
    arm = evidence_dir / "linux-arm64.evidence.json"
    original = arm.read_bytes()
    arm.unlink()
    with pytest.raises(FileNotFoundError, match="linux-arm64"):
        promote_mod.promote(evidence_dir)
    arm.write_bytes(original)
    # The system-Python locks need offline evidence from Python 3.14 itself.
    system = evidence_dir / "linux-arm64-cp314.evidence.json"
    original = system.read_bytes()
    system.unlink()
    with pytest.raises(FileNotFoundError, match="linux-arm64-cp314"):
        promote_mod.promote(evidence_dir)
    system.write_text(json.dumps({**json.loads(original), "python": "3.12.12"}), encoding="utf-8")
    with pytest.raises(ValueError, match="did not run Python 3.14"):
        promote_mod.promote(evidence_dir)
    system.write_bytes(original)
    if tag == SEMVER_TAG:
        tag_revision = "f" * 40
        with pytest.raises(ValueError, match="tag points"):
            promote_mod.promote(evidence_dir)
        tag_revision = sources["projects"]["chatty"]["revision"]
        for path in (arm, system):
            saved = path.read_bytes()
            damaged = json.loads(saved)
            damaged["runtime"].clear()
            path.write_text(json.dumps(damaged), encoding="utf-8")
            with pytest.raises(ValueError, match="MCP"):
                promote_mod.promote(evidence_dir)
            path.write_bytes(saved)
        saved = arm.read_bytes()
        damaged = json.loads(saved)
        del damaged["upgrade"]["named_corpora"]
        arm.write_text(json.dumps(damaged), encoding="utf-8")
        with pytest.raises(ValueError, match="verified upgrade"):
            promote_mod.promote(evidence_dir)
        arm.write_bytes(saved)
        assert not run_calls
    view_calls = 0
    promote_mod.promote(evidence_dir)
    assert len(run_calls) == 2
    assert "upload" in run_calls[0] and "edit" in run_calls[1]
    edit = run_calls[1]
    assert "--latest" in edit and tag in edit
    assert edit[edit.index("--title") + 1] == f"Chatty Suite {tag.rsplit('-', 1)[1]}"
    if tag == SEMVER_TAG:
        latest_tag = "laptop-2026.12.6"
        view_calls = 0
        with pytest.raises(RuntimeError, match="GitHub reports laptop-2026.12.6 as latest"):
            promote_mod.promote(evidence_dir)


def test_readme_and_installers_release_contract() -> None:
    sources = json.loads((RELEASE_DIR / "sources.json").read_text(encoding="utf-8"))
    manifest_sha = (RELEASE_DIR / "manifest.sha256").read_text().split()[0]
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    links = re.findall(r"https?://[^\s)'\x22]+/install\.(?:sh|ps1)\b", readme)
    pins = [
        re.fullmatch(
            r"https://raw\.githubusercontent\.com/lanl/chatty/([0-9a-f]{40})/release/(install\.(?:ps1|sh))",
            link,
        )
        for link in links
    ]
    assert len(pins) == 4 and all(pins), links
    assert len({pin[1] for pin in pins if pin}) == 1
    assert sorted(pin[2] for pin in pins if pin) == [
        "install.ps1",
        "install.ps1",
        "install.sh",
        "install.sh",
    ]
    assert (
        f"https://github.com/lanl/chatty/releases/download/{sources['tag']}/manifest.json" in readme
    )
    assert INSTALL_SH.read_text(encoding="utf-8").count(manifest_sha) == 1
    assert INSTALL_PS1.read_text(encoding="utf-8").count(manifest_sha) == 1

    if sys.platform != "win32":
        syntax = subprocess.run(["/bin/sh", "-n", str(INSTALL_SH)], capture_output=True, text=True)
        assert syntax.returncode == 0, syntax.stderr


def test_indexing_suites_resolve_pdf_and_ocr_extras_from_local_wheels(tmp_path: Path) -> None:
    import zipfile

    spec = importlib.util.spec_from_file_location("release_prepare", RELEASE_DIR / "prepare.py")
    assert spec and spec.loader
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)
    suite_roots, wheel_path = prepare.suite_roots, prepare.wheel_path

    def create_wheel(project: str, extras: list[str]) -> None:
        with zipfile.ZipFile(wheel_path(tmp_path, project), "w") as archive:
            archive.writestr(
                "package.dist-info/METADATA",
                "".join(f"Provides-Extra: {extra}\n" for extra in extras),
            )

    create_wheel("chatty", ["rag"])
    create_wheel("text-fetch", [])
    assert f"text-fetch @ {wheel_path(tmp_path, 'text-fetch').as_uri()}" in suite_roots(tmp_path)
    create_wheel("chatty", ["rag", "index"])
    with pytest.raises(ValueError, match="text-fetch revision"):
        suite_roots(tmp_path)
    create_wheel("text-fetch", ["docling", "ocr-macos"])
    create_wheel("chatty", ["rag", "index", "mcp"])
    assert f"chatty[rag,mcp] @ {wheel_path(tmp_path, 'chatty').as_uri()}" in suite_roots(tmp_path)
    assert (
        f"text-fetch[docling,ocr-macos] @ {wheel_path(tmp_path, 'text-fetch').as_uri()}"
        in suite_roots(tmp_path)
    )


def _load_release_module(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"release_{name}", RELEASE_DIR / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("tag", ["laptop-2026.12.6", SEMVER_TAG])
def test_assemble_publishes_system_python_locks(tmp_path: Path, tag: str) -> None:
    prepare = _load_release_module("prepare")
    prepare.SOURCES["tag"] = tag
    prepare.BASE = f"https://github.com/lanl/chatty/releases/download/{tag}"
    projects = prepare.SOURCES["projects"]
    rows = {}
    for name in projects:
        wheel = prepare.wheel_path(tmp_path, name)
        wheel.write_bytes(f"wheel-{name}".encode())
        rows[name] = {
            "version": projects[name]["version"],
            "url": f"{prepare.BASE}/{wheel.name}",
            "sha256": _sha256(wheel.read_bytes()),
        }
    names = [*prepare.PLATFORMS.values()]
    names += [target + prepare.SYSTEM_SUFFIX for target in prepare.SYSTEM_TARGETS]
    for lock in names:
        numpy = {
            "version": lock,
            "url": f"https://files.pythonhosted.org/{lock}.whl",
            "sha256": "0" * 64,
        }
        mcp = {**numpy, "url": "https://files.pythonhosted.org/mcp.whl"}
        (tmp_path / f"{lock}.json").write_text(json.dumps({**rows, "numpy": numpy, "mcp": mcp}))

    prepare.assemble(tmp_path)

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["tag"] == tag
    if tag == SEMVER_TAG:
        assert manifest["version"] == "1.0.0"
    else:
        assert "version" not in manifest
    system = manifest["system_python"]
    assert system["python"] == prepare.SYSTEM_PYTHON
    assert sorted(system["platforms"]) == sorted(prepare.SYSTEM_TARGETS)
    for target, lock in system["platforms"].items():
        txt = tmp_path / f"{target}-cp314.txt"
        assert lock["requirements"] == {
            "url": f"{prepare.BASE}/{txt.name}",
            "sha256": _sha256(txt.read_bytes()),
        }
        assert lock["packages"]["numpy"]["version"] == f"{target}-cp314"
        lines = txt.read_text().splitlines()
        assert (
            f"chatty[rag,mcp] @ {rows['chatty']['url']} --hash=sha256:{rows['chatty']['sha256']}"
            in lines
        )
    # The installer platforms keep their own locks, separate from the system-Python ones.
    assert manifest["platforms"]["linux-arm64"]["packages"]["numpy"]["version"] == "linux-arm64"

    if tag == SEMVER_TAG:
        (tmp_path / "linux-arm64-cp314.json").write_text(json.dumps(rows))
        with pytest.raises(ValueError, match="missing MCP"):
            prepare.assemble(tmp_path)

    (tmp_path / "linux-arm64-cp314.json").write_text(json.dumps({**rows, "chatty": rows["litkit"]}))
    with pytest.raises(ValueError, match="linux-arm64-cp314 resolved a different chatty wheel"):
        prepare.assemble(tmp_path)


def test_system_python_resolution_names(monkeypatch: pytest.MonkeyPatch) -> None:
    prepare = _load_release_module("prepare")

    def interpreter(system: str, machine: str, version: str) -> None:
        monkeypatch.setattr(prepare.platform, "system", lambda: system)
        monkeypatch.setattr(prepare.platform, "machine", lambda: machine)
        monkeypatch.setattr(prepare.platform, "python_version", lambda: version)

    interpreter("Linux", "aarch64", prepare.PYTHON)
    assert prepare.lock_name() == "linux-arm64"
    interpreter("Linux", "aarch64", prepare.SYSTEM_PYTHON)
    assert prepare.lock_name() == "linux-arm64-cp314"
    assert "linux-arm64-cp314" in prepare.TORCH_CPU and "linux-x86_64-cp314" in prepare.TORCH_CPU
    interpreter("Darwin", "arm64", prepare.SYSTEM_PYTHON)
    with pytest.raises(ValueError, match="No release lock"):
        prepare.lock_name()


def test_readme_system_python_commands_install_the_release_locks() -> None:
    sources = json.loads((RELEASE_DIR / "sources.json").read_text(encoding="utf-8"))
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    verify_system = _load_release_module("verify_system")
    base = f"https://github.com/lanl/chatty/releases/download/{sources['tag']}"
    for target in ("linux-x86_64", "linux-arm64"):
        command = verify_system.system_command(readme, target)
        assert re.findall(r"https?://\S+", command) == [f"{base}/{target}-cp314.txt"]
        assert {"--no-index", "--no-deps", "--require-hashes"} <= set(command.split())
    with pytest.raises(ValueError, match="windows-x64"):
        verify_system.system_command(readme, "windows-x64")
    # Release verification puts the models where the README tells an image build to.
    assert f"export HF_HOME={verify_system.MODELS}\nchatty models --download\n" in readme


def test_release_distinguishes_repositories_from_distributions(tmp_path: Path) -> None:
    import zipfile

    prepare = _load_release_module("prepare")
    projects = prepare.SOURCES["projects"]
    names = {"chatty": "chatty-cli", "text-fetch": "chatty-text-fetch", "litkit": "chatty-litkit"}
    packages = {}
    for repo, distribution in names.items():
        source = projects[repo]
        source["distribution"] = distribution
        wheel = prepare.wheel_path(tmp_path, repo)
        assert (
            wheel.name == f"{distribution.replace('-', '_')}-{source['version']}-py3-none-any.whl"
        )
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr(
                "package.dist-info/METADATA",
                "Provides-Extra: mcp\nProvides-Extra: index\n"
                "Provides-Extra: docling\nProvides-Extra: ocr-macos\n",
            )
        source.update(url=wheel.as_uri(), sha256=prepare.digest(wheel))
        packages[distribution] = {key: source[key] for key in ("url", "sha256", "version")}

    assert set(prepare.suite_roots(tmp_path)) == {
        f"chatty-cli[rag,mcp] @ {projects['chatty']['url']}",
        f"chatty-text-fetch[docling,ocr-macos] @ {projects['text-fetch']['url']}",
        f"chatty-litkit @ {projects['litkit']['url']}",
    }
    packages["mcp"] = {"version": "1.19", "url": "https://example.org/mcp.whl", "sha256": "0" * 64}
    (tmp_path / "native.json").write_text(json.dumps(packages))
    prepare.write_lock(tmp_path, "native", projects)
    assert "chatty-cli[rag,mcp] @ " in (tmp_path / "native.txt").read_text()
