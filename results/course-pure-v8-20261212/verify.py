import csv
import json
from pathlib import Path
import sys


config, kind, model, run = sys.argv[1:]
run = Path(run)
tasks = json.loads(Path(config).read_text())["tasks"]
with (run / "episodes.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
with (run / "results.csv").open(newline="") as f:
    summary = list(csv.DictReader(f))
assert len(rows) == sum(len(t["formal_episodes"]) for t in tasks.values())
assert len(summary) == len(tasks)
for task, settings in tasks.items():
    episodes = settings["formal_episodes"]
    matched = [row for row in rows if row["model"] == model and row["task"] == task]
    assert len(episodes) == len(matched)
    for state, row in zip(episodes, matched):
        assert all(str(value) == row[key] if not isinstance(value, list)
                   else value == json.loads(row[key]) for key, value in state.items())
        assert row["success"] in ("0", "1") and 0 < int(row["steps"]) <= settings["max_episode_steps"]
        assert not row["error"] and not row["video_error"]
        first = row["first_stable_grasp"]
        assert bool(first) == (row["consecutive_grasp"] == "True")
        if first:
            assert 1 <= int(first) <= int(row["steps"])
        if kind == "heldout":
            assert Path(row["video"]).is_file() and Path(row["video"]).stat().st_size > 0
        assert len(json.loads(row["source_init_xyz"])) == len(json.loads(row["target_init_xyz"])) == 3
    count, = [row for row in summary if row["model"] == model and row["task"] == task]
    assert int(count["episodes"]) == len(episodes)
    assert int(count["successes"]) == sum(int(r["success"]) for r in matched)
print(f"Verified {kind}/{model}: {len(rows)} complete episodes")
