"""Exercise the published installer and retain its release provenance in a disposable profile."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from suite_version import check_manifest_version

HERE = Path(__file__).resolve().parent
WINDOWS = sys.platform == "win32"
MACOS = sys.platform == "darwin"


def checked_download(url: str, expected: str) -> bytes:
    with urlopen(url, timeout=60) as response:
        data: bytes = response.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {url}")
    return data


def install_environment(tmp: Path) -> dict[str, str]:
    if sys.platform == "win32":
        # The workflow creates this local standard user specifically for the registry/PATH test.
        assert os.getlogin().lower() == "chattytest" and not ctypes.windll.shell32.IsUserAnAdmin()
        assert Path.home().name.lower() == "chattytest", Path.home()
        system = Path(os.environ["SYSTEMROOT"])
        paths = [system / "System32", system / "System32/WindowsPowerShell/v1.0"]
        env = {**os.environ, "PATH": os.pathsep.join(map(str, paths))}
    else:
        assert os.getuid() != 0
        home, tools = tmp / "home with spaces", tmp / "tools"
        home.mkdir()
        tools.mkdir()
        for name in [
            "uname",
            "df",
            "cut",
            "mkdir",
            "rmdir",
            "perl",
            "mktemp",
            "rm",
            "mv",
            "chmod",
            "curl",
            "readlink",
            "cat",
            "tar",
            "ln",
            "locale",
            "grep",
            "awk",
            "tail",
            "du",
            "ls",
            "tee",
            "dirname",
            "basename",
        ] + (
            ["sw_vers", "sysctl", "shasum", "plutil"] if MACOS else ["getconf", "sha256sum", "gzip"]
        ):
            path = shutil.which(name, path="/usr/bin:/bin:/usr/sbin")
            assert path, name
            (tools / name).symlink_to(path)
        env = {
            "HOME": str(home),
            "SHELL": "/bin/zsh" if MACOS else "/bin/bash",
            "PATH": str(tools),
            "TMPDIR": str(tmp),
        }
    env = {
        k: v
        for k, v in env.items()
        if not k.startswith(("OPENAI_", "CHATTY_", "HF_", "LITKIT_"))
        and k not in {"API_KEY", "BASE_URL", "RAG_WORKSPACE"}
    }
    for name in ("git", "cc", "cl", "clang", "gcc", "uv", "python", "python3", "py"):
        assert shutil.which(name, path=env["PATH"]) is None, name
    return env


def with_tesseract(path: str, cwd: Path) -> str:
    """Add the Tesseract a user installs for scanned PDFs, and no other system tool."""
    recorded = HERE / "ocr.json"
    if not recorded.exists():
        raise SystemExit(
            f"{recorded} is missing. The workflow must install Tesseract and record its path there "
            "before the quickstart check, which OCRs a scanned PDF."
        )
    tesseract = Path(json.loads(recorded.read_bytes())["tesseract"])
    if not tesseract.is_file():
        raise SystemExit(f"{recorded} names {tesseract}, which does not exist.")
    if WINDOWS:
        directory = tesseract.parent
    else:
        directory = cwd / "ocr tools"
        directory.mkdir(exist_ok=True)
        (directory / "tesseract").symlink_to(tesseract)
    return os.pathsep.join((path, str(directory)))


def remove_when_unloaded(path: Path) -> None:
    """Delete a module once Windows releases it. Chatty's search worker exits after 60 idle seconds."""
    deadline = time.monotonic() + 90
    while True:
        try:
            path.unlink()
            return
        except PermissionError:
            if not WINDOWS or time.monotonic() > deadline:
                raise
            time.sleep(2)


def fresh_shell(command: str, cwd: Path, env: dict[str, str]) -> str:
    if WINDOWS:
        # A child of the original shell otherwise inherits its pre-install PATH.
        command = (
            "$ErrorActionPreference='Stop'; "
            "$env:Path += ';' + [Environment]::GetEnvironmentVariable('Path','User'); " + command
        )
        args = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command]
    else:
        args = [env["SHELL"], "-ic", command]
    return subprocess.check_output(
        args, cwd=cwd, env=env, text=True, stdin=subprocess.DEVNULL
    ).strip()


def command_path(name: str, cwd: Path, env: dict[str, str]) -> Path:
    lookup = (
        f"(Get-Command {name} -CommandType Application).Source" if WINDOWS else f"command -v {name}"
    )
    return Path(fresh_shell(lookup, cwd, env))


def install(command: str, cwd: Path, env: dict[str, str]) -> None:
    shell = (
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command"]
        if WINDOWS
        else ["/bin/sh", "-c"]
    )
    subprocess.run([*shell, command], cwd=cwd, env=env, stdin=subprocess.DEVNULL, check=True)


def check_windows_no_modify_path(command: str, root: Path, cwd: Path, env: dict[str, str]) -> Path:
    get_path = "[Environment]::GetEnvironmentVariable('Path','User')"
    prior_path = fresh_shell(get_path, cwd, env)
    shell = ["powershell.exe", "-NoProfile", "-NonInteractive"]
    with (
        (cwd / "manual-install.log").open("w+b") as log,
        subprocess.Popen(
            [*shell, "-Command", command + " -NoModifyPath"], cwd=cwd, env=env, stdout=log
        ) as proc,
    ):
        deadline = time.monotonic() + 120
        while not (root / "install.log").exists():
            assert proc.poll() is None and time.monotonic() < deadline, "Installer did not start"
            time.sleep(0.1)
        busy = subprocess.run(
            [*shell, "-ExecutionPolicy", "Bypass", "-File", str(HERE / "install.ps1"), "-Clean"],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
        )
        assert busy.returncode and "operation is in progress" in busy.stderr, busy
        exit_code = proc.wait(timeout=1200)
        log.seek(0)
        output = log.read().decode(errors="replace")
        print(output, flush=True)
        assert exit_code == 0
    # Under -NoModifyPath the printed commands must work in the original shell.
    commands = [line.strip() for line in output.splitlines() if line.startswith("  & '")]
    assert len(commands) == 2, commands
    demo_env = {
        **env,
        "CHATTY_CORPORA_DIR": str(cwd / "manual corpora"),
        "HF_HOME": str(cwd / "manual empty cache"),
        "HF_HUB_OFFLINE": "1",
    }
    for line, expected in zip(
        commands, (b"Created corpus 'demo'", b"used hotplates instead"), strict=True
    ):
        result = subprocess.check_output(
            [*shell, "-Command", line + "; exit $LASTEXITCODE"], cwd=cwd, env=demo_env
        )
        assert expected in result, result
    assert not Path(demo_env["HF_HOME"]).exists()
    (active,) = (root / "runtimes").glob("suite.*")
    stale = root / "runtimes/suite.000000000000"
    stale.mkdir()
    (stale / ".chatty-suite-runtime").touch()
    status = fresh_shell(command + " -Status", cwd, env)
    assert "Status:    installed" in status and str(active) in status, status
    install(command + " -Clean", cwd, env)
    assert list((root / "runtimes").iterdir()) == [active]
    assert fresh_shell(get_path, cwd, env) == prior_path
    subprocess.run([str(active / "commands/chatty.exe"), "--version"], cwd=cwd, env=env, check=True)
    return active


def check_posix_destination(root: Path, bin_dir: Path, cwd: Path, env: dict[str, str]) -> None:
    # Pre-existing unrelated files or symlinks must survive a failed activation.
    root.mkdir(parents=True)
    dest = root / "current"
    dest.mkdir()
    for entry in (dest / "next", dest):
        entry.write_text("user file")
        run = subprocess.run(
            ["/bin/sh", str(HERE / "install.sh")], cwd=cwd, env=env, capture_output=True, text=True
        )
        assert run.returncode and "already exists" in run.stderr, run
        assert not entry.is_symlink() and entry.read_text() == "user file"
        assert not (root / "runtimes").exists()
        entry.unlink()
        if dest.is_dir():
            dest.rmdir()
    root.rmdir()

    # Unrelated regular file in ~/.local/bin must not be overwritten.
    bin_dir.mkdir(parents=True, exist_ok=True)
    existing_file = bin_dir / "chatty"
    existing_file.write_text("#!/bin/sh\necho unrelated\n")
    run = subprocess.run(
        ["/bin/sh", str(HERE / "install.sh")], cwd=cwd, env=env, capture_output=True, text=True
    )
    assert run.returncode and "already exists" in run.stderr, run
    assert not existing_file.is_symlink() and "unrelated" in existing_file.read_text()
    assert not (root / "runtimes").exists()
    existing_file.unlink()

    # Unrelated symlink in ~/.local/bin must not be overwritten.
    unrelated_target = cwd / "unrelated-litkit"
    unrelated_target.write_text("#!/bin/sh\necho other\n")
    existing_link = bin_dir / "litkit"
    existing_link.symlink_to(unrelated_target)
    run = subprocess.run(
        ["/bin/sh", str(HERE / "install.sh")], cwd=cwd, env=env, capture_output=True, text=True
    )
    assert run.returncode and "already exists" in run.stderr, run
    assert existing_link.is_symlink() and os.readlink(existing_link) == str(unrelated_target)
    assert not (root / "runtimes").exists()
    existing_link.unlink()
    unrelated_target.unlink()


def check_posix_shells(
    bin_dir: Path,
    user_home: Path,
    work: Path,
    env: dict[str, str],
    *,
    expect_bashrc: bool,
) -> None:
    zdotdir = user_home / ".config/zsh settings"
    zshrc = zdotdir / ".zshrc"
    shell_rc = zshrc if MACOS else user_home / ".bashrc"
    assert shell_rc.is_file(), shell_rc
    # Dotfiles must not be created under umask 077.
    assert stat.S_IMODE(shell_rc.stat().st_mode) & 0o077 != 0, oct(shell_rc.stat().st_mode)
    if not expect_bashrc:
        assert not (user_home / ".bash_profile").exists(), "Unsolicited .bash_profile created"
        assert not (user_home / ".bashrc").exists(), "Unsolicited .bashrc created"

    fish_conf = user_home / ".config/fish/conf.d/chatty-suite.fish"
    assert fish_conf.is_file() and "$HOME/.local/bin" in fish_conf.read_text(), fish_conf

    for rc in (
        zshrc,
        user_home / ".bash_login",
        user_home / ".bashrc",
        user_home / ".bash_profile",
    ):
        if rc.is_file():
            assert "Application Support/ChattySuite" not in rc.read_text(), rc

    checks = [("/bin/bash", "-lic")]
    if MACOS:
        checks.extend([("/bin/zsh", "-ic"), ("/bin/zsh", "-lic")])
    if expect_bashrc:
        checks.append(("/bin/bash", "-ic"))
    for shell, mode in checks:
        command = 'printf "%s\\n" "$PATH"; command -v chatty text-fetch litkit'
        result = subprocess.check_output([shell, mode, command], cwd=work, env=env, text=True)
        path, *commands = result.strip().splitlines()
        assert path.split(os.pathsep).count(str(bin_dir)) == 1, (shell, mode, path)
        expected = [str(bin_dir / name) for name in ("chatty", "text-fetch", "litkit")]
        assert commands == expected, result


def check_posix_uninstall(
    root: Path, bin_dir: Path, user_home: Path, cwd: Path, env: dict[str, str]
) -> None:
    unrelated = bin_dir / "unrelated-tool"
    unrelated.write_text("keep me\n")
    user_cfg = user_home / ".config/chatty/config.toml"
    user_cfg.parent.mkdir(parents=True, exist_ok=True)
    had_cfg = user_cfg.exists()
    if not had_cfg:
        user_cfg.write_text("# user config\n")

    run = subprocess.run(
        ["/bin/sh", str(HERE / "install.sh"), "--uninstall"],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Preserved user configuration" in run.stdout, run.stdout
    assert not root.exists(), root
    for name in ("chatty", "text-fetch", "litkit"):
        link = bin_dir / name
        assert not link.exists() and not link.is_symlink(), link
    assert unrelated.read_text() == "keep me\n"
    unrelated.unlink()

    zdotdir = user_home / ".config/zsh settings"
    for rc in (zdotdir / ".zshrc", user_home / ".bash_login", user_home / ".bashrc"):
        if rc.is_file():
            assert "# Chatty laptop suite commands" not in rc.read_text(), rc
    assert not (user_home / ".config/fish/conf.d/chatty-suite.fish").exists()
    assert user_cfg.exists(), "Uninstall removed user config"
    if not had_cfg:
        user_cfg.unlink()


def installer_command(readme: str, target: str) -> str:
    for block in re.finditer(r"<!-- install-([\w -]+) -->\n```\w+\n(.*?)\n```", readme, re.S):
        if target in block[1].split():
            return block[2]
    raise ValueError(f"No published installer command for {target}")


def install_baseline(baseline: dict[str, str], target: str, cwd: Path, env: dict[str, str]) -> None:
    """Run the prior release's published instructions."""
    with urlopen(
        f"https://raw.githubusercontent.com/lanl/chatty/{baseline['instructions_revision']}/README.md",
        timeout=60,
    ) as response:
        previous_command = installer_command(response.read().decode("utf-8"), target)
    install(previous_command, cwd, env)


def fixture_probe(runtime: Path, mode: str, work: Path, env: dict[str, str]) -> str:
    python = runtime / ("Scripts/python.exe" if WINDOWS else "bin/python")
    return subprocess.check_output(
        [str(python), "-I", str(HERE / "probe_data.py"), mode], cwd=work, env=env, encoding="utf-8"
    ).strip()


def check_passage(work: Path, env: dict[str, str], title: str, passage: str) -> None:
    output = fresh_shell('chatty retrieve "How much rain did the copper gauge collect?"', work, env)
    assert re.search(re.escape(title) + r" \[chunk \d+\]\s+" + re.escape(passage), output), output
    print(output, flush=True)


def build_prior_fixture(
    user_home: Path, quickstart: Path, work: Path, original: Path, offline: dict[str, str]
) -> tuple[str, str, dict[Path, str]]:
    config = user_home / ".config/chatty/config.toml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        'session_path = "./saved sessions"\nrag_workspace = "./workspace"\nrag_provider = "litkit"\n'
    )
    corpus = work / "corpus/rain-gauge.xml"
    corpus.parent.mkdir()
    shutil.copyfile(quickstart / "example/articles/rain-gauge.xml", corpus)
    fresh_shell(
        "text-fetch tarball create --xml-dir corpus --out shards/rain.tar.gz", work, offline
    )
    workspace = work / "workspace"
    fresh_shell(
        "litkit --build-only --faiss-writer --tar-dir shards --papers-index flat --chunks-index flat",
        work,
        {**offline, "LITKIT_WORKSPACE": str(workspace)},
    )

    title, passage = fixture_probe(original, "create", work, offline).splitlines()
    check_passage(work, offline, title, passage)
    (session_file,) = (work / "saved sessions").glob("*.json")
    paths = (
        corpus,
        work / "shards/rain.tar.gz",
        workspace / "indices/papers.faiss",
        workspace / "indices/chunks.faiss",
        workspace / "sqlite/litkit.sqlite3",
        work / "named-corpora.json",
        config,
        session_file,
    )
    digests = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

    return title, passage, digests


def exercise_upgrade(
    command: str,
    cwd: Path,
    work: Path,
    env: dict[str, str],
    root: Path,
    bin_dir: Path | None,
    user_home: Path,
    manifest_sha: str,
    baseline: dict[str, str],
    target: str,
) -> tuple[Path, dict[str, object]]:
    legacy_root = user_home / "Library/Application Support/ChattySuite"

    def active_runtime(expected_root: Path | None = None) -> Path:
        runtime = command_path("chatty", work, env).resolve().parent.parent
        assert runtime.parent == (expected_root or root).resolve() / "runtimes", runtime
        return runtime

    python_path = Path("Scripts/python.exe" if WINDOWS else "bin/python")
    path_command = "$env:Path" if WINDOWS else 'printf "%s\\n" "$PATH"'
    initial = active_runtime()
    assert (initial / "manifest.sha256").read_text().strip() == manifest_sha
    assert (root / "install.log").is_file() and (root / "install.log").stat().st_size > 0
    for name in ("chatty", "text-fetch", "litkit"):
        resolved = command_path(name, work, env).resolve()
        assert resolved.parent.parent == initial, (name, resolved, initial)
        if not WINDOWS:
            assert bin_dir is not None
            assert os.readlink(bin_dir / name) == str(root / "current" / name)

    # Exercise the guide and assertions that shipped with this immutable wheel.
    sources = json.loads((HERE / "sources.json").read_bytes())
    revision = sources["projects"]["chatty"]["revision"]
    published = cwd / "published-quickstart"
    for relative in ("ci/check_quickstart.py", "docs/laptop-quickstart.md"):
        local_file = published / relative
        local_file.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(
            f"https://raw.githubusercontent.com/lanl/chatty/{revision}/{relative}", timeout=60
        ) as response:
            local_file.write_bytes(response.read())
    quickstart = cwd / "研究 field notes"
    fresh_path = with_tesseract(fresh_shell(path_command, work, env), cwd)
    fresh_env = {**env, "PATH": fresh_path}
    subprocess.run(
        [
            str(initial / python_path),
            "-I",
            str(published / "ci/check_quickstart.py"),
            str(quickstart),
        ],
        cwd=work,
        env=fresh_env,
        check=True,
    )

    previous_manifest = json.loads(
        checked_download(
            f"https://github.com/lanl/chatty/releases/download/{baseline['tag']}/manifest.json",
            baseline["manifest_sha256"],
        )
    )
    check_manifest_version(previous_manifest, baseline["tag"])
    first_linux = target.startswith("linux-") and target not in previous_manifest["platforms"]

    def check_status() -> None:
        if WINDOWS:
            status = fresh_shell(command + " -Status", cwd, env)
        else:
            status = subprocess.check_output(
                ["/bin/sh", str(HERE / "install.sh"), "--status"], cwd=cwd, env=env, text=True
            )
            assert "linked" in status, status
        assert "Status:    installed" in status, status
        assert f"Suite tag: {sources['tag']}" in status.splitlines(), status

    check_status()
    if not WINDOWS:
        assert bin_dir is not None
        check_posix_shells(bin_dir, user_home, work, env, expect_bashrc=not MACOS)
        # Exercise --uninstall on the clean install so baseline installs into a clean legacy state.
        if not first_linux:
            check_posix_uninstall(root, bin_dir, user_home, cwd, env)
    else:
        user_file = root / "workspace.txt"
        user_file.write_text("research notes")
        for _ in range(2):
            install(command + " -Uninstall", cwd, env)
            assert list(root.iterdir()) == [user_file] and user_file.read_text() == "research notes"
        user_file.unlink()
        root.rmdir()

    # Reuse the downloaded models and build an independent index with the prior suite.
    if first_linux:
        # No prior published Linux lock exists. Exercise a changed manifest on the
        # verified installation and keep its provenance distinct in the evidence.
        baseline_root = root
        original = initial
        (original / "manifest.sha256").write_text(
            hashlib.sha256(b"prior Linux fixture").hexdigest()
        )
        previous_versions = {
            name: fresh_shell(f"{name} --version", work, env).split()[-1]
            for name in ("chatty", "text-fetch", "litkit")
        }
    else:
        install_baseline(baseline, target, cwd, env)
        baseline_root = legacy_root if MACOS and legacy_root.is_dir() else root
        original = active_runtime(baseline_root)
        assert original != initial
        assert (original / "manifest.sha256").read_text().strip() == baseline["manifest_sha256"]
        previous_versions = {
            name: p["version"] for name, p in previous_manifest["projects"].items()
        }
    for name, version in previous_versions.items():
        assert command_path(name, work, env).resolve().parent.parent == original
        assert fresh_shell(f"{name} --version", work, env).split()[-1] == version

    shared_cache = user_home / ".cache/chatty-suite/hf_cache"
    hf_cache = shared_cache if shared_cache.is_dir() else quickstart / "hf_cache"
    offline = {
        **env,
        "LITKIT_FORCE_DEVICE": "cpu",
        "HF_HOME": str(hf_cache),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    title, passage, digests = build_prior_fixture(user_home, quickstart, work, original, offline)

    def check_preserved() -> None:
        for p, digest in digests.items():
            assert hashlib.sha256(p.read_bytes()).hexdigest() == digest, f"Installer changed {p}"

    # A bad manifest pin must stop the real installer with the working suite still selected.
    script = "install.ps1" if WINDOWS else "install.sh"
    source = (HERE / script).read_text(encoding="utf-8")
    assert source.count(manifest_sha) == 1
    damaged = cwd / script
    damaged.write_text(source.replace(manifest_sha, "0" * 64), encoding="utf-8")
    shell = (
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]
        if WINDOWS
        else ["/bin/sh"]
    )
    rejected = subprocess.run(
        [*shell, str(damaged)], cwd=cwd, env=env, capture_output=True, text=True
    )
    mismatch = "SHA-256 mismatch" if WINDOWS else "manifest.json: FAILED"
    assert rejected.returncode != 0 and mismatch in rejected.stdout + rejected.stderr, rejected
    assert active_runtime(baseline_root) == original

    # Exercise the agent offer and opt-in against the real, pinned installers and wheel.
    agent_env = {**env, "CLAUDE_CONFIG_DIR": "Claude settings"}
    (cwd / agent_env["CLAUDE_CONFIG_DIR"]).mkdir()
    (user_home / ".gemini").mkdir(exist_ok=True)
    claude_guide = cwd / agent_env["CLAUDE_CONFIG_DIR"] / "skills/chatty-corpus/SKILL.md"
    shared_guide = user_home / ".agents/skills/chatty-corpus/SKILL.md"
    install(command, cwd, agent_env)
    assert not claude_guide.exists() and not shared_guide.exists()
    active = active_runtime()
    assert active != original and (active / "manifest.sha256").read_text().strip() == manifest_sha
    check_status()
    if MACOS:
        assert not legacy_root.exists(), f"Legacy runtime was not migrated/removed: {legacy_root}"
    path = fresh_shell(path_command, work, env)
    if WINDOWS:
        suite_paths = [
            Path(p).resolve() for p in path.split(os.pathsep) if Path(p).is_relative_to(root)
        ]
        assert suite_paths == [active / "commands"], suite_paths
    else:
        assert bin_dir is not None
        assert str(bin_dir) in path.split(os.pathsep), path
        assert not any("Application Support/ChattySuite" in p for p in path.split(os.pathsep)), path
    check_preserved()
    check_passage(work, offline, title, passage)
    fixture_probe(active, "read", work, offline)
    print(fixture_probe(active, "ivfpq", work, offline), flush=True)

    shared_guide.parent.mkdir(parents=True)
    shared_guide.write_bytes(b"personal guide")
    install(
        command + (" -InstallAgentGuides" if WINDOWS else " --install-agent-guides"), cwd, agent_env
    )
    assert shared_guide.read_bytes() == b"personal guide"
    expected = subprocess.check_output(
        [command_path("chatty", work, env), "skill"], cwd=work, env=env
    )
    assert claude_guide.read_bytes() == expected
    assert active_runtime() == active, "Reinstall duplicated the runtime"
    check_preserved()
    if not WINDOWS:
        assert bin_dir is not None
        check_posix_shells(
            bin_dir, user_home, work, env, expect_bashrc=not MACOS or baseline_root == legacy_root
        )

    # Create synthetic stale runtimes before repair to verify automatic pruning (keep active + 1).
    for stale_name in ("suite.stale000001", "suite.stale000002"):
        stale = root / "runtimes" / stale_name
        stale.mkdir(parents=True, exist_ok=True)
        (stale / ".chatty-suite-runtime").touch()

    # Damage a native dependency without changing package metadata or the release marker.
    # A reinstall must repair it even though pip check and the CLI versions still pass.
    site = active / ("Lib" if WINDOWS else "lib/python3.12") / "site-packages/faiss"
    extensions = list(site.glob("_swigfaiss*.pyd" if WINDOWS else "_swigfaiss*.so"))
    assert extensions, site
    for extension in extensions:
        remove_when_unloaded(extension)
    install(command, cwd, env)
    repaired = active_runtime()
    assert repaired != active
    remaining = sorted(p.resolve() for p in (root / "runtimes").glob("suite.*"))
    assert remaining == sorted([active.resolve(), repaired.resolve()]), remaining
    check_preserved()
    fixture_probe(repaired, "read", work, offline)

    # Verify --clean removes all inactive runtimes.
    if WINDOWS:
        # Windows cannot delete files a running program has loaded, so -Clean must wait for
        # a program still running from the runtime it removes, such as Chatty's search worker.
        started = cwd / "inactive-runtime-program.started"
        with subprocess.Popen(
            [
                str(active / python_path),
                "-c",
                "import pathlib, sys, time; pathlib.Path(sys.argv[1]).touch(); time.sleep(30)",
                str(started),
            ],
            cwd=cwd,
            env=env,
        ) as running:
            deadline = time.monotonic() + 60
            while not started.exists():
                assert running.poll() is None and time.monotonic() < deadline, running.returncode
                time.sleep(0.2)
            cleaned = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(HERE / "install.ps1"),
                    "-Clean",
                ],
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
            )
            print(cleaned.stdout, cleaned.stderr, sep="\n", flush=True)
            assert cleaned.returncode == 0, cleaned
            assert "Waiting up to 90 seconds" in cleaned.stdout, cleaned
            assert running.poll() == 0, "-Clean finished while a program still ran from it"
    else:
        subprocess.run(
            ["/bin/sh", str(HERE / "install.sh"), "--clean"], cwd=cwd, env=env, check=True
        )
    assert [p.resolve() for p in (root / "runtimes").glob("suite.*")] == [repaired.resolve()]
    check_status()

    return repaired, {
        "baseline": "first-platform fixture" if first_linux else "published release",
        "from": None if first_linux else baseline["tag"],
        "from_manifest_sha256": None if first_linux else baseline["manifest_sha256"],
        "from_chatty": previous_versions["chatty"],
        "title": title,
        "passage": passage,
        "retrieved_before_and_after": True,
        "ivfpq_retrieval": "passed",
        "named_corpora": "passed",
        "migrated_legacy_layout": baseline_root == legacy_root,
        "pruning": "auto-pruned to active + 1 previous; --clean removed inactive",
        "preserved_sha256": {p.name: digest for p, digest in digests.items()},
    }


def verify(target: str, evidence: Path) -> None:
    os_name, arch = {
        "macos-arm64": ("Darwin", "arm64"),
        "windows-x64": ("Windows", "AMD64"),
        "linux-x86_64": ("Linux", "x86_64"),
        "linux-arm64": ("Linux", "aarch64"),
    }[target]
    assert (platform.system(), platform.machine()) == (os_name, arch)
    readme = (HERE.parent / "README.md").read_text(encoding="utf-8")
    command = installer_command(readme, target)
    installer = "install.ps1" if WINDOWS else "install.sh"
    sources = json.loads((HERE / "sources.json").read_text())
    base = f"https://github.com/lanl/chatty/releases/download/{sources['tag']}"
    urls = re.findall(r"https?://[^\s'\x22)]+", command)
    assert len(urls) == 1 and re.fullmatch(
        r"https://raw\.githubusercontent\.com/lanl/chatty/[0-9a-f]{40}/release/"
        + re.escape(installer),
        urls[0],
    ), f"README must pin {installer} to a full Git commit"
    checked_download(urls[0], hashlib.sha256((HERE / installer).read_bytes()).hexdigest())
    manifest_sha = (HERE / "manifest.sha256").read_text().split()[0]
    manifest = json.loads(checked_download(f"{base}/manifest.json", manifest_sha))
    check_manifest_version(manifest, sources["tag"])
    assert manifest["python"] == (HERE / ".python-version").read_text().strip()
    for name, source in sources["projects"].items():
        project = manifest["projects"][name]
        assert project["revision"] == source["revision"] and project["version"] == source["version"]
    lock = manifest["platforms"][target]
    requirements = lock["requirements"]
    checked_download(requirements["url"], requirements["sha256"])

    with TemporaryDirectory() as tmp:
        cwd = Path(tmp).resolve()
        assert all(not (p / ".git").exists() for p in (cwd, *cwd.parents))
        env = install_environment(cwd)
        user_home = Path(env["USERPROFILE"] if WINDOWS else env["HOME"])
        root = (
            Path(env["LOCALAPPDATA"]) / "ChattySuite"
            if WINDOWS
            else user_home / ".local/share/chatty-suite"
        )
        bin_dir = None if WINDOWS else user_home / ".local/bin"
        assert not root.exists(), f"Expected a clean test profile: {root}"
        if not WINDOWS:
            assert bin_dir is not None
            check_posix_destination(root, bin_dir, cwd, env)
            # Existing login profile and fish config should be updated; unsolicited bashrc must not be created.
            (user_home / ".bash_login").write_text('[ -f "$HOME/.bashrc" ] && . "$HOME/.bashrc"\n')
            if MACOS:
                (user_home / ".zshenv").write_text('ZDOTDIR="$HOME/.config/zsh settings"\n')
            (user_home / ".config/fish").mkdir(parents=True)
        print(command, flush=True)
        manual_runtime = check_windows_no_modify_path(command, root, cwd, env) if WINDOWS else None
        install(command, cwd, env)
        if manual_runtime:
            assert command_path("chatty", cwd, env).resolve().parent.parent == manual_runtime
        work = cwd / "research project"
        work.mkdir()

        active, upgrade = exercise_upgrade(
            command,
            cwd,
            work,
            env,
            root,
            bin_dir,
            user_home,
            manifest_sha,
            sources["upgrade_from"],
            target,
        )
        python = str(active / ("Scripts/python.exe" if WINDOWS else "bin/python"))
        report = json.loads((active / "pip-report.json").read_text(encoding="utf-8"))
        installed = {}
        for row in report["install"]:
            name = re.sub(r"[-_.]+", "-", row["metadata"]["name"]).lower()
            download = row["download_info"]
            installed[name] = {
                "version": row["metadata"]["version"],
                "url": download["url"],
                "sha256": download["archive_info"]["hashes"]["sha256"],
            }
        assert installed == lock["packages"], "pip installed artifacts outside the manifest"
        subprocess.run([python, "-I", "-m", "pip", "check"], cwd=work, env=env, check=True)
        versions = {}
        for name, source in sources["projects"].items():
            assert command_path(name, work, env).resolve().parent.parent == active
            result = fresh_shell(f"{name} --version", work, env)
            assert result.split()[-1] == source["version"], result
            assert "--help" in fresh_shell(f"{name} --help", work, env)
            versions[name] = result
        probe = subprocess.check_output(
            [python, "-I", str(HERE / "probe.py")], cwd=work, env=env, text=True
        )
        runtime = json.loads(probe.splitlines()[-1])
        assert Path(runtime["executable"]) == Path(python) and runtime["machine"] == arch
        assert runtime["python"] == manifest["python"]
        assert Path(runtime["base_prefix"]).resolve().is_relative_to(root.resolve() / "python")
        assert runtime["faiss_cpu_distribution"] == installed["faiss-cpu"]["version"]
        if target.startswith("linux-"):
            assert bin_dir is not None
            check_posix_uninstall(root, bin_dir, user_home, cwd, env)
        context = HERE / "runner.json"
        runner = json.loads(context.read_bytes()) if context.exists() else os.environ
        run_id = runner.get("GITHUB_RUN_ID")
        result_data = {
            "run": f"https://github.com/{runner['GITHUB_REPOSITORY']}/actions/runs/{run_id}"
            if run_id
            else None,
            "attempt": runner.get("GITHUB_RUN_ATTEMPT"),
            "workflow_revision": runner.get("GITHUB_SHA"),
            "runner_image": runner.get("ImageVersion", platform.platform()),
            "platform": target,
            "commands": command.splitlines(),
            "cwd": str(work),
            "manifest_sha256": manifest_sha,
            "requirements_sha256": requirements["sha256"],
            "verified_wheels": len(installed),
            "pip_check": "passed",
            "cli": versions,
            "cli_help": "passed",
            "reinstall": "reused runtime",
            "repair": "replaced runtime with missing FAISS extensions",
            "invalid_manifest": "rejected, prior runtime still active",
            "symlink_collision_guard": "passed" if not WINDOWS else "n/a",
            "uninstall": "passed",
            "quickstart": "published install, cold model cache, Markdown/TXT/PDF import, CPU retrieval, physical PDF page citation",
            "upgrade": upgrade,
            "pip": report["pip_version"],
            "runtime": runtime,
        }
        print(json.dumps(result_data, indent=2), flush=True)
        result_data["packages"] = installed
        evidence.write_text(json.dumps(result_data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    verify(sys.argv[1], Path(sys.argv[2]).resolve())
