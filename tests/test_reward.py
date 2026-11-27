import csv

from rl.reward import VerifierReward
from rl.train_grpo import build_dataset
from tasks.registry import HELDOUT_TASKS

REF = open("solutions/reference_astar.py").read()


def test_dataset_uses_only_train_tasks_and_distinct_maps():
    ds = build_dataset(rows_per_task=5, n_maps=4, seed=0)
    held = {t.id for t in HELDOUT_TASKS}
    assert not held & set(ds["task_id"])
    assert len(set(ds["map_offset"])) == len(ds)  # every row has its own maps
    assert len(set(ds["uid"])) == len(ds)


def test_reward_scores_and_masks_env_errors(tmp_path, monkeypatch):
    log = tmp_path / "r.csv"
    R = VerifierReward(n_maps=3, workers=2, log_path=str(log))
    good = [{"role": "assistant", "content": f"```python\n{REF}\n```"}]
    bad = [{"role": "assistant", "content": "no code"}]
    r = R(prompts=None, completions=[good, bad, good, bad], task_id=["t06_dense"] * 4,
          map_offset=[0, 0, 12, 12], uid=["a", "a", "b", "b"])
    assert r[0] > 0.9 and r[1] == 0.0 and r[2] > 0.9 and r[3] == 0.0
    rows = list(csv.DictReader(open(log)))
    assert rows[0]["pass"] == "2" and rows[0]["no_submission"] == "2"

    # environment errors get the group's mean reward, i.e. zero advantage
    import rl.reward as rw
    from verifier.verify import ENV_ERROR, Verdict
    real = rw.verify_jobs
    monkeypatch.setattr(rw, "verify_jobs", lambda jobs, pool: [Verdict(ENV_ERROR, 0.0, False)] + real(jobs[1:], pool=pool))
    r = R(prompts=None, completions=[good, good, bad], task_id=["t06_dense"] * 3, map_offset=[0, 0, 0], uid=["a"] * 3)
    assert abs(r[0] - (r[1] + r[2]) / 2) < 1e-9
    R.pool.shutdown()
