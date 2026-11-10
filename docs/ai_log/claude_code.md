# Claude Code log

## 2026-11-10: park attempt 1, restart `ns1-series` from the addon zip

**1. State found (read-only).** `main` = `origin/main` = `bb4da40`. Nothing was
committed to `main` (its reflog was last touched on 2026-10-14). The previous
Claude Code session (5–6 Nov) made six commits on `ns1-series` on top of `main`.
It added the NS1 pre-registration draft unchanged, then edited it. It wrote
`src/ns1_series.py` (front detection, H2 helpers),
its own `scripts/make_ns1_runsheet.py` (blinding), `docs/PRIORS_PROVENANCE.md`,
three test files and a `.gitignore` block, and it put a header on the hCG
report. It never used `kinetiflow_ns1_addon.zip`. Uncommitted at the start:
a trailing blank line in `phone_capture/Start KinetiFlow.command`, written
2026-11-10 23:04 and not by a Claude session; the zip, staged; and the
untracked `KINETIFLOW RESEARCH PAPER IRIS 2026.pdf`.

**2. Attempt 1 saved.** `ns1-series` was renamed to `ns1-attempt-1`. The
launcher change was committed there as `7918c21` ("Claude Code attempt 1,
incomplete, kept for reference"). Not committed: the zip (as instructed) and
the PDF (0.46 MB, on disk since 13 Oct, so not attempt-1 work). Both are still
untracked in the working tree. There were no videos and no files over 10 MB.

**3. New `ns1-series`.** Branched from `main` (`bb4da40`). The zip was
unzipped at the repo root. None of its five files existed beforehand:

- `docs/PREREG_NS1_v1.md`, byte-identical to the draft attempt 1 started from
  (SHA-256 `412f06b8…0480805`)
- `scripts/analyze_ns1_series.py`
- `scripts/make_ns1_runsheet.py` (differs from the one attempt 1 wrote)
- `scripts/power_ns1_h2.py`
- `tests/test_ns1_series.py`

**4. Tests.** `.venv-review/bin/python -m pytest` (Python 3.12.14, pytest 9.1.1):
`183 passed, 1 warning in 82.02s`. That is 163 existing tests plus 20 in
`tests/test_ns1_series.py`. No import or path failures. The warning is the
existing torch `UserWarning` in `tests/test_aphynity.py:49`.

**5.** This log and the five unzipped files were committed on `ns1-series`.
The zip was not.
