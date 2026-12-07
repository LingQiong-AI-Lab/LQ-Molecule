"""Transactional RNG/window state and quality provenance for guided trajectories."""
import random
import numpy as np
import torch
from window_policy import NoSafeAnchor


def snapshot(state):
    value = dict(vars(state))
    # append() replaces/clones tensors, but mutates these containers.
    value.update(buffer=state.buffer.copy(), outputs=state.outputs[:], trace=state.trace[:])
    return dict(state=value, python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore(state, saved):
    value = saved['state'].copy()
    value.update(buffer=value['buffer'].copy(), outputs=value['outputs'][:], trace=value['trace'][:])
    vars(state).clear()
    vars(state).update(value)
    random.setstate(saved['python']); np.random.set_state(saved['numpy'])
    torch.set_rng_state(saved['torch']); torch.cuda.set_rng_state_all(saved['cuda'])


def hold(state, take, safe):
    if not safe:
        raise NoSafeAnchor('No accepted output or independently screened unchanged initial structure to hold')
    start = state.index
    current = state.buffer[start]
    for _ in range(take):
        state.index += 1
        state.buffer[state.index] = current.detach().clone()
        state.outputs.append(state.buffer[state.index])
    state.buffer = {i: x for i, x in state.buffer.items() if i >= state.index-24}
    state.trace.append(dict(start_frame=start, end_frame=state.index,
                            accepted_future_frames=0, held_frames=take))


class Quality:
    def __init__(self):
        self.status = ['INITIAL']
        self.valid = [False]  # initial observation is not a generated prediction
        self.segment = [-1]
        self.context = [False]
        self.next_segment = 0
        self.had_gap = False
        self.held_ids = set()

    def append(self, status, take, start):
        held = status == 'HELD'
        if held:
            self.had_gap = True
            self.held_ids.update(range(start+1, start+take+1))
            self.next_segment += 1
        self.status.extend([status]*take)
        self.valid.extend([not held]*take)
        self.segment.extend([-1 if held else self.next_segment]*take)
        self.context.extend([self.had_gap]*take)

    def mask_history(self, features):
        # Do not present repeated fallback positions as observed dynamics.
        for j, frame_id in enumerate(features['core_history_frame_id'][0].tolist()):
            if frame_id in self.held_ids:
                for key in ('core_history_valid','core_history_xyz','core_history_time_ns'):
                    features[key][0,j] = 0
                features['core_history_frame_id'][0,j] = -1
        return features

    def arrays(self):
        return dict(quality_schema_version=np.asarray('1'), frame_status=np.asarray(self.status),
                    prediction_valid_mask=np.asarray(self.valid, dtype=bool),
                    segment_id=np.asarray(self.segment, dtype=np.int64),
                    context_degraded=np.asarray(self.context, dtype=bool))
