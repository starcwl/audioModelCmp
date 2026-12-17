"""Exercise the public init entry point without installing host packages or models."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
DEB = (Path("/etc/os-release").read_text() if Path("/etc/os-release").is_file() else "")
DEB = any(line.startswith(("ID=debian", "ID=ubuntu")) or
          line.startswith("ID_LIKE=") and any(name in line for name in ("debian", "ubuntu"))
          for line in DEB.splitlines())


@unittest.skipUnless(DEB, "apt-path checks require a Debian/Ubuntu host")
class BootstrapTest(unittest.TestCase):
    def run_init(self, *, missing=True, skip=False, apt_fail=False, needs_venv=False):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for script in ("init.sh", "system_deps.sh", "locked_env.sh"):
                shutil.copy(ROOT / script, root / script)
            (root / "uv.lock").write_text("test fixture\n")
            bindir = root / "bin"
            bindir.mkdir()
            for name in ("dirname", "uname", "mkdir", "curl", "tar", "bzip2", "sha256sum", "chmod", "rm", "cut"):
                (bindir / name).symlink_to(shutil.which(name))
            if not missing:
                (bindir / "ffmpeg").symlink_to("/bin/true")
            if needs_venv:
                (root / "missing_venv").touch()
            self.write(bindir / "python3", """
                case "$1" in
                    -c) [ ! -f "$WORK/missing_venv" ]; exit $? ;;
                    -m)
                        if [ "$2" = pip ] && [ "$3" = --version ]; then exit 0; fi
                        printf 'reached Python dependency install\n'
                        exit 42 ;;
                esac
                exit 1
            """)
            self.write(bindir / "uv", """
                if [ "$1" = --version ]; then printf 'uv 0.13.15\n'; exit 0; fi
                case " $* " in
                    *" sync "*" --locked "*) ;;
                    *) exit 43 ;;
                esac
                printf 'reached Python dependency install\n'
                exit 42
            """)
            self.write(bindir / "sudo", 'exec "$@"')
            self.write(bindir / "apt-get", """
                printf '%s\n' "$*" >> "$WORK/apt.log"
                [ "$FAIL_APT" = 1 ] && exit 91
                if [ "$1" = install ]; then
                    for arg in "$@"; do
                        case "$arg" in
                            ffmpeg)
                                printf '#!/bin/bash\nexit 0\n' > "$WORK/bin/ffmpeg"
                                chmod +x "$WORK/bin/ffmpeg" ;;
                            python3-venv) /bin/rm -f "$WORK/missing_venv" ;;
                        esac
                    done
                fi
                exit 0
            """)
            (root / ".venv" / "bin").mkdir(parents=True)
            (root / ".venv" / "bin" / "python").symlink_to(bindir / "python3")
            result = subprocess.run(
                ["/bin/bash", "init.sh", "--lite"], cwd=root, text=True, capture_output=True,
                env=dict(PATH=str(bindir), WORK=str(root), FAIL_APT=str(int(apt_fail)),
                         AUDIOCMP_NO_SYSTEM_INSTALL=str(int(skip)), CURL_CA_BUNDLE="/unused/test-ca"),
                timeout=10,
            )
            log = root / "apt.log"
            return result, log.read_text().splitlines() if log.exists() else []

    @staticmethod
    def write(path, body):
        path.write_text("#!/bin/bash\n" + body)
        os.chmod(path, 0o755)

    def test_missing_ffmpeg_installs_only_ffmpeg_and_continues(self):
        result, apt = self.run_init()
        self.assertEqual(apt, ["update", "install -y --no-install-recommends ffmpeg"])
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("Locked setup failed", result.stderr)
        self.assertIn("reached Python dependency install", result.stdout)

    def test_existing_dependencies_do_not_touch_apt(self):
        result, apt = self.run_init(missing=False)
        self.assertEqual(apt, [])
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("Locked setup failed", result.stderr)

    def test_missing_venv_is_installed_and_rechecked(self):
        result, apt = self.run_init(missing=False, needs_venv=True)
        self.assertEqual(apt, ["update", "install -y --no-install-recommends python3-venv"])
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("Locked setup failed", result.stderr)

    def test_opt_out_names_dependency_without_calling_apt(self):
        result, apt = self.run_init(skip=True)
        self.assertEqual(apt, [])
        self.assertEqual(result.returncode, 2)
        self.assertIn("ffmpeg", result.stderr)

    def test_failed_apt_stops_before_downloading_models(self):
        result, apt = self.run_init(apt_fail=True)
        self.assertEqual(apt, ["update"])
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("reached Python dependency install", result.stdout)
        self.assertIn("installation failed", result.stderr)
