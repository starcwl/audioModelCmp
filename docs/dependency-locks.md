# Linux CPU dependency locks

Both uv projects target CPython 3.12.16 on Linux x86-64. The default
environment and the separate Jev environment cannot share Transformers.
`requirements.txt` is only for the unlocked, non-Linux-x86-64 lite fallback.

When deliberately updating a dependency, use uv 0.13.15 and update the
appropriate `pyproject.toml` together with its `uv.lock`:

```bash
uv lock --python 3.12.16
uv lock --project lock/jev --python 3.12.16
```

Review the lock diff; rerun `bash init.sh` and `bash test.sh` on Linux x86-64.
The first init on an old environment, or one with a changed lock, reinstalls
packages from the lock rather than treating matching versions as proof that
they came from the locked artifacts. Afterwards init reuses the verified
dependency set. The test command only checks the existing environment.

For system library updates, change the Docker base digest and/or apt snapshot
deliberately, and rebuild with `bash init.sh --container`. This is a package
graph lock, not a guarantee of identical image IDs on rebuild or identical
inference timings across hosts. Preserve the run metadata and WAV manifests
when comparing runs.
