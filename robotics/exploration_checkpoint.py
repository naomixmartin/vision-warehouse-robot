"""Persist exploration history and atomically publish completed SLAM checkpoints."""
import json
import os
from pathlib import Path
import shutil
import time
import uuid
import numpy as np


def state_of(exp):
    return {'stage': exp.stage, 'visited': sorted(exp.visited_goals), 'failed': sorted(exp.failed_goals), 'fine_records': [[list(g), v.tolist()] for g, v in exp.fine_records.items()], 'pending_visit': None if exp.pending_visit is None else [list(exp.pending_visit[0]), exp.pending_visit[1].tolist()], 'stage_goals': exp.stage_goals.copy(), 'goal_outcomes': exp.goal_outcomes, 'retry_rounds': exp.retry_rounds, 'total_recoveries': exp.total_recoveries}


def restore_state(exp, state):
    """Restore history, but choose a fresh route from the current localized pose."""
    if state['stage'] not in ('coarse', 'fine'):
        raise ValueError('Invalid checkpoint stage')
    exp.stage = state['stage']
    exp.visited_goals = {tuple(g) for g in state['visited']}
    exp.failed_goals = {tuple(g) for g in state['failed']}
    exp.fine_records = {tuple(g): np.asarray(v, dtype=np.int8) for g, v in state['fine_records']}
    pending = state['pending_visit']
    exp.pending_visit = None if pending is None else (tuple(pending[0]), np.asarray(pending[1], dtype=np.int8))
    exp.stage_goals = dict(state['stage_goals'])
    exp.goal_outcomes = [tuple(v) for v in state['goal_outcomes']]
    exp.retry_rounds = int(state['retry_rounds'])
    exp.total_recoveries = int(state['total_recoveries'])
    exp.status = 'idle'
    exp.goal = None


def read_checkpoint(directory):
    directory = Path(directory).resolve()
    if (directory/'latest.json').is_file():
        directory = directory/json.loads((directory/'latest.json').read_text())['directory']
    state = json.loads((directory/'state.json').read_text())
    if state['version'] != 1 or not all((directory/f'graph.{ext}').is_file() and (directory/f'graph.{ext}').stat().st_size for ext in ('posegraph', 'data')):
        raise ValueError('Incomplete or unsupported checkpoint')
    return directory, state


def commit_checkpoint(root, state, serialize, write_map, keep=3):
    """Publish a new checkpoint only after both graph files and metadata exist."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    name = f'checkpoint_{time.time_ns()}_{uuid.uuid4().hex[:8]}'
    temporary = root/f'.{name}'
    temporary.mkdir()
    try:
        serialize(temporary/'graph')
        write_map(temporary)
        (temporary/'state.json').write_text(json.dumps(state, allow_nan=False))
        read_checkpoint(temporary)
        os.replace(temporary, root/name)
        pointer = root/'.latest.tmp'
        pointer.write_text(json.dumps({'directory': name}))
        os.replace(pointer, root/'latest.json')
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    for old in sorted(root.glob('checkpoint_*'), reverse=True)[keep:]:
        shutil.rmtree(old)
    return root/name
