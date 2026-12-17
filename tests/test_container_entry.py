"""Exercise the container dispatch without a Docker daemon."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ContainerEntryTest(unittest.TestCase):
    def test_two_commands_use_the_same_image_and_isolate_the_env(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            for name in ("init.sh", "test.sh", "container_run.sh"):
                shutil.copyfile(ROOT / name, path / name)
            docker = path / "docker"
            digest = "sha256:" + "a" * 64
            docker.write_text(f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >> calls
if [[ "$1" = build ]]; then printf '%s\\n' {digest} > "$5"; fi
""")
            docker.chmod(0o755)
            env = dict(os.environ, PATH=f"{work}:{os.environ['PATH']}")
            def execute(*args):
                return subprocess.run(["bash", *args], cwd=path, env=env,
                                      text=True, capture_output=True, timeout=10)
            self.assertEqual(execute("test.sh", "--container").returncode, 2)
            init = execute("init.sh", "--container", "--lite")
            self.assertEqual(init.returncode, 0, init.stderr)
            test = execute("test.sh", "--container", "--only", "smart_public")
            self.assertEqual(test.returncode, 0, test.stderr)
            runs = [line for line in (path / "calls").read_text().splitlines()
                    if line.startswith("run ")]
            self.assertEqual(len(runs), 2)
            self.assertIn(f"{digest} bash init.sh --lite", runs[0])
            self.assertIn(f"{digest} bash test.sh --only smart_public", runs[1])
            self.assertIn("--network none", runs[1])
            self.assertIn("container-state/venv,target=/work/.venv", runs[1])
