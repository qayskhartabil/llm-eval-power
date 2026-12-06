import json

from llm_eval_power.cli import main


def test_cli_single_run(tmp_path, capsys):
    cfg = tmp_path / "design.json"
    cfg.write_text(json.dumps({
        "factors": {"arm": ["a", "b"]}, "n_scenarios": 10, "n_replicates": 4,
        "baseline": 0.5, "effects": {"arm[b]": 1.0},
    }))
    assert main([str(cfg), "--test", "arm[b]", "--sims", "20", "--seed", "1"]) == 0
    out = capsys.readouterr().out
    assert "Power for arm[b]" in out


def test_cli_curve(tmp_path, capsys):
    cfg = tmp_path / "design.json"
    cfg.write_text(json.dumps({"factors": {"arm": ["a", "b"]}, "n_scenarios": 10, "baseline": 0.5, "effects": {"arm[b]": 1.0}}))
    assert main([str(cfg), "--test", "arm[b]", "--sims", "20", "--seed", "1", "--curve", "n_replicates", "1,3"]) == 0
    out = capsys.readouterr().out
    assert "n_replicates" in out and "power" in out
