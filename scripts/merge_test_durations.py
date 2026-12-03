#   Copyright 2022 - 2026 The PyMC Labs Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Merge the test durations recorded by CI jobs into pytest-split's ``.test_durations``.

Usage::

    python scripts/merge_test_durations.py .test_durations collected.txt runs/123 runs/456 ...

A run directory holds one CI run's ``durations-latest-*`` artifacts, ``durations.json`` files of seconds per test.
A test gets the median of its timings over the runs, and a test with no new timing keeps its old value.
Tests not listed in ``collected.txt``, one test id per line, are dropped.
It refuses to write when fewer than half of the collected tests have new timings.
"""

import json
import statistics
import sys
from pathlib import Path


def main(durations: Path, collected: Path, *runs: Path) -> None:
    """Write the merged durations over ``durations``."""
    old = json.loads(durations.read_text())
    samples: dict[str, list[float]] = {}
    for run in runs:
        for path in run.glob("durations-latest-*/durations.json"):
            for test, seconds in json.loads(path.read_text()).items():
                samples.setdefault(test, []).append(seconds)
    tests = collected.read_text().splitlines()
    merged = {}
    for test in tests:
        if test in samples:
            merged[test] = round(statistics.median(samples[test]), 3)
        elif test in old:
            merged[test] = old[test]
    measured = sum(test in samples for test in merged)
    print(f"{len(tests)} collected: {measured} measured, {len(merged) - measured} kept")
    # no or too few artifacts, or no tests collected: keep the file as it is
    if not measured or measured < len(tests) / 2:
        sys.exit("fewer than half of the collected tests have new timings; not writing")
    durations.write_text(json.dumps(merged, indent=4, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
