"""The root launcher takes the match from the command line."""

import importlib.util
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parent.parent / "football_match_analysis.py"


def _apply(argv):
    spec = importlib.util.spec_from_file_location("launcher_under_test", LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # __name__ is not "__main__", so nothing runs
    environ = {}
    return module.apply_arguments(argv, environ), environ


def test_a_url_and_a_round_become_the_environment():
    rest, environ = _apply(["https://www.whoscored.com/matches/1/live/x-y", "Matchweek 3"])
    assert environ == {
        "MATCH_ANALYSIS_URL": "https://www.whoscored.com/matches/1/live/x-y",
        "MATCH_ANALYSIS_ROUND": "Matchweek 3",
    }
    assert rest == []


def test_a_url_alone_leaves_the_round_to_the_default():
    rest, environ = _apply(["https://www.whoscored.com/matches/1/live/x-y"])
    assert "MATCH_ANALYSIS_ROUND" not in environ and rest == []


def test_no_arguments_change_nothing():
    rest, environ = _apply([])
    assert rest == [] and environ == {}


def test_other_arguments_pass_through_untouched():
    rest, environ = _apply(["--something"])
    assert rest == ["--something"] and environ == {}


def test_the_pipeline_file_can_be_run_directly(tmp_path):
    """The editor's Run button runs the file with its own folder on sys.path.

    That used to fail at once with "No module named 'football_analysis'". The run
    is killed as soon as it has printed the fixture, which is what matters here.
    The minute is a limit for a loaded machine: the imports alone passed the
    old 12 seconds when the suite ran in parallel.
    """
    import os
    import subprocess
    import sys
    import threading

    pipeline = LAUNCHER.parent / "football_analysis" / "pipeline" / "football_match_analysis.py"
    env = {**os.environ, "MATCH_ANALYSIS_URL": "http://127.0.0.1:9/matches/1/live/a-b"}
    process = subprocess.Popen(
        [sys.executable, str(pipeline)],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    limit = threading.Timer(60, process.kill)
    limit.start()
    output = ""
    try:
        for line in process.stdout:
            output += line
            if "Fixture" in line:
                break
    finally:
        limit.cancel()
        process.kill()
        process.communicate()
    assert "ModuleNotFoundError" not in output
    assert "Fixture" in output
