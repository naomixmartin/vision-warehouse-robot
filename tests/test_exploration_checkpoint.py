"""Exercise checkpoint rotation, failed serialization, and history restoration without ROS."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
from robotics.exploration_checkpoint import state_of, restore_state, read_checkpoint, commit_checkpoint


def main():
    exp = SimpleNamespace(stage='fine', visited_goals={(1.0, 2.0)}, failed_goals={(3.0, 4.0)}, fine_records={(1.0, 2.0): np.array([-1, 0, 1], dtype=np.int8)}, pending_visit=((2.0, 3.0), np.array([-1, 0], dtype=np.int8)), stage_goals={'coarse': 4, 'fine': 1, 'single': 0}, goal_outcomes=[(1.0, 2.0, 'reached', 2, 0.02)], retry_rounds=0, total_recoveries=2)
    state = {'version': 1, 'exploration': state_of(exp), 'pose': [0, 0, 0]}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        def serialize(path):
            for ext in ('posegraph', 'data'):
                path.with_suffix('.'+ext).write_bytes(b'test')
        def write_map(directory):
            (directory/'map.pgm').write_bytes(b'test')
        for _ in range(4):
            newest = commit_checkpoint(root, state, serialize, write_map)
        assert len(list(root.glob('checkpoint_*'))) == 3
        assert read_checkpoint(root)[0] == newest
        def fail(path):
            path.with_suffix('.posegraph').write_bytes(b'incomplete')
        try:
            commit_checkpoint(root, state, fail, write_map)
        except ValueError:
            pass
        else:
            raise AssertionError('Incomplete graph accepted')
        assert read_checkpoint(root)[0] == newest
        assert len(list(root.glob('checkpoint_*'))) == 3
        restored = SimpleNamespace()
        restore_state(restored, read_checkpoint(root)[1]['exploration'])
        assert restored.status == 'idle' and restored.goal is None
        assert state_of(restored) == state_of(exp)
    print('Checkpoint rotation, incomplete-write rejection, and exploration history round-trip passed.')


if __name__ == '__main__':
    main()
