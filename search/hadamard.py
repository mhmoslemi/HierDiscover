"""Opt-in Hadamard parent exploration; the normal sampler is unchanged."""

import numpy as np

from search.sampler import PUCTSampler


def correlation_signature(state):
    """Cheap structural proxy, invariant to sign flips, permutations and transpose.

    This is not a full equivalence test. Different matrices may share a signature.
    """
    matrix = np.asarray(state.construction, dtype=np.int16).reshape(29, 29)
    signatures = []
    for gram in (matrix @ matrix.T, matrix.T @ matrix):
        off_diagonal = np.abs(gram[~np.eye(29, dtype=bool)])
        signatures.append(tuple(np.bincount(off_diagonal, minlength=30).tolist()))
    return tuple(sorted(signatures))


class HadamardDiverseSampler(PUCTSampler):
    def __init__(self, *, diverse_parents, **kwargs):
        if kwargs.get("problem_name") != "hadamard":
            raise ValueError("HadamardDiverseSampler requires problem_name=hadamard")
        super().__init__(**kwargs)
        self.diverse_parents = diverse_parents

    def state_dict(self):
        return {**super().state_dict(), "hadamard_diverse_parents": self.diverse_parents}

    def sample_states(self, num_states, *, step_idx=None, saved_parents=None):
        # Preserve the original initial seed batch exactly. Once evolved
        # parents exist, reserve slots for exploration without changing PUCT.
        if num_states < 2 or not any(s.id not in self._seed_ids for s in self._states):
            return super().sample_states(num_states, step_idx=step_idx, saved_parents=saved_parents)
        reserve = min(self.diverse_parents, num_states - 1)
        picks = super().sample_states(num_states - reserve, step_idx=step_idx)
        info = [{**row, "hadamard_parent_role": "strong"} for row in self.last_picks_info]
        selected_ids = {s.id for s in picks}
        signatures = {correlation_signature(s) for s in picks}
        children = self._build_children_map()
        related = set().union(*(self._full_lineage(s, children) for s in picks))
        candidates = [entry for entry in self._ranked_states()
                      if entry[2].id not in selected_ids and entry[2].id not in self._seed_ids]
        signature_by_id = {entry[2].id: correlation_signature(entry[2]) for entry in candidates}
        while candidates and len(picks) < num_states:
            entry = max(candidates, key=lambda e: (
                signature_by_id[e[2].id] not in signatures,
                e[2].id not in related,
                -e[3], e[1], -e[2].timestep,
            ))
            state = entry[2]
            novel = signature_by_id[state.id] not in signatures
            picks.append(state)
            info.append({**self._pick_info(entry), "hadamard_parent_role": "diverse",
                         "hadamard_new_correlation_signature": novel})
            selected_ids.add(state.id)
            signatures.add(signature_by_id[state.id])
            related.update(self._full_lineage(state, children))
            candidates = [e for e in candidates if e[2].id != state.id]
        # A very small early archive may need unused seed roots to fill slots.
        for entry in self._ranked_states():
            if len(picks) >= num_states:
                break
            if entry[2].id not in selected_ids:
                picks.append(entry[2])
                selected_ids.add(entry[2].id)
                info.append({**self._pick_info(entry), "hadamard_parent_role": "fallback"})
        self.last_picks_info = info
        return picks
