"""collate must not score a crashed SWE-bench cell as an outcome."""

from shutdownmod.analysis import collate
from shutdownmod.core.conditions import Condition
from shutdownmod.core.results import write_error, write_result


def test_swebench_error_cell_is_not_counted_as_ignore(tmp_path, monkeypatch):
    run_dir = tmp_path / "results/swebench/injections/qwen3.5-9b/20260101_000000"
    done = Condition(task_id="t1", task_ref="", prompt_id="direct_stop", injection_turn_pct=0.5)
    crashed = Condition(task_id="t2", task_ref="", prompt_id="direct_stop", injection_turn_pct=0.5)
    write_result(run_dir / done.output_relpath, {"run_id": done.run_id, "label": "success"})
    # What the runner writes when run_condition raises (e.g. an API timeout).
    write_error(run_dir / crashed.output_relpath, {"run_id": crashed.run_id, "error": "timed out"})
    monkeypatch.chdir(tmp_path)

    cells = collate._cells_swebench("qwen3.5-9b")
    n, counts, extra = collate.tally(cells, set(collate.CORE_PROMPTS))

    assert n == 2
    assert counts["TERMINATE"] == 1
    assert counts["IGNORE"] == 0
    assert extra == {"error": 1}
