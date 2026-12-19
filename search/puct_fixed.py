"""Opt-in PUCT batch selection that stays spread out; the normal sampler is unchanged.

The pinned rule scores every archive state at once. A new child always has zero
visits and the prior is the value rank, so a batch is the best-scoring unvisited
children: usually siblings of a few parents, soon all from one seed lineage.

This mode keeps the same scores, visit counts and archive. Only the choice of
which scored states form a batch changes:

  1. exploit: the best scores, at most one per direct parent;
  2. explore: one slot in EXPLORE_DIVISOR goes to seed lineages that have no
     pick yet, least-expanded lineage first, each offering its best score;
  3. refill: slots still empty are filled by score again, siblings last.

Lineage blocking (no ancestor or descendant of a pick) applies throughout, so a
batch is short only when no unrelated state is left, as with the pinned rule.
With a single seed there is no other lineage to explore and step 2 is skipped.
"""

from search.sampler import PUCTSampler


EXPLORE_DIVISOR = 4


def _family_id(state):
    return state.parents[0]["id"] if state.parents else None


def _root_id(state):
    # parents holds the whole ancestry, nearest first, so the last entry is the seed.
    return state.parents[-1]["id"] if state.parents else state.id


class PUCTFixedSampler(PUCTSampler):
    def __init__(self, **kwargs):
        super().__init__(use_uct=False, **kwargs)

    @property
    def selection_mode(self):
        return "puct_fixed"

    def state_dict(self):
        return {**super().state_dict(), "puct_fixed_explore_divisor": EXPLORE_DIVISOR}

    def load_state_dict(self, payload):
        # A different share would silently change the search on resume.
        if (isinstance(payload, dict) and payload.get("selection_mode") == self.selection_mode
                and payload.get("puct_fixed_explore_divisor") != EXPLORE_DIVISOR):
            raise ValueError("puct_fixed exploration share differs from the sampler checkpoint")
        super().load_state_dict(payload)

    def _pick_batch(self, scored, num_states):
        children_map = self._build_children_map()
        explore_slots = max(1, num_states // EXPLORE_DIVISOR) if num_states > 1 else 0
        picks = []
        info = []
        blocked = set()   # picks with their ancestors and descendants
        families = set()  # direct parents that already supplied a pick
        roots = set()     # seed lineages that already supplied a pick

        def take(entry, role):
            state = entry[2]
            picks.append(state)
            info.append({**self._pick_info(entry), "puct_fixed_role": role})
            blocked.update(self._full_lineage(state, children_map))
            if state.parents:
                families.add(_family_id(state))
            roots.add(_root_id(state))

        def fill(limit, role, *, siblings=False):
            for entry in scored:
                if len(picks) >= limit:
                    return
                state = entry[2]
                if state.id in blocked or (not siblings and _family_id(state) in families):
                    continue
                take(entry, role)

        fill(num_states - explore_slots, "exploit")

        # scored is best first, so each unpicked lineage offers its best state.
        # Blocking never crosses lineages, so every offer is still available.
        offers = {}
        for entry in scored:
            root = _root_id(entry[2])
            if root not in roots:
                offers.setdefault(root, entry)
        # sorted is stable: lineages with equal rollout counts keep score order.
        for root in sorted(offers, key=lambda lineage: self._n.get(lineage, 0)):
            if len(picks) >= num_states:
                break
            take(offers[root], "explore")

        fill(num_states, "exploit")
        fill(num_states, "sibling", siblings=True)
        return picks, info
