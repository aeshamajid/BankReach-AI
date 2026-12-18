from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/evaluation'))
import final_test_evaluation as evaluation
from student2_common import ROOT


def fake_git(branch, remote):
    def run(command, **kwargs):
        args = command[1:]
        if args[0] == 'show':
            return (ROOT / args[1].split(':', 1)[1]).read_bytes()
        if args[0] == 'branch':
            return branch.encode()
        if args[0] == 'rev-parse':
            return b'aaa'
        if args[0] == 'ls-remote':
            return (remote + '\trefs/heads/feature/student2-models-evaluation-app').encode()
        raise AssertionError(command)
    return run


def test_final_evaluation_rejects_wrong_branch(monkeypatch):
    monkeypatch.setattr(evaluation.subprocess, 'check_output', fake_git('main', 'aaa'))
    with pytest.raises(RuntimeError, match='authorized feature branch'):
        evaluation.require_frozen_commit()


def test_final_evaluation_rejects_unpushed_freeze(monkeypatch):
    monkeypatch.setattr(evaluation.subprocess, 'check_output', fake_git('feature/student2-models-evaluation-app', 'bbb'))
    with pytest.raises(RuntimeError, match='Push frozen decisions'):
        evaluation.require_frozen_commit()


def test_final_evaluation_cannot_repeat(monkeypatch, tmp_path):
    (tmp_path / 'student2_final_test_metrics.json').write_text('{}')
    monkeypatch.setattr(evaluation, 'TABLES', tmp_path)
    with pytest.raises(FileExistsError, match='already exists'):
        evaluation.main()
