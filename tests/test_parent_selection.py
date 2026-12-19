"""puct_fixed spreads a batch over families and lineages; puct itself is unchanged."""

import random
from types import SimpleNamespace

from search.puct_fixed import EXPLORE_DIVISOR, PUCTFixedSampler, _family_id, _root_id
from search.sampler import PUCTSampler, State, make_sampler, parent_selection_mode


GROUPS = 8
GROUP_SIZE = 20
EXPLORE = GROUPS // EXPLORE_DIVISOR


def _seeds(count):
    return [SimpleNamespace(code="", value=0.5, raw_score=2.0) for _ in range(count)]


def _sampler(cls=PUCTFixedSampler, seeds=GROUPS, **options):
    # AC1 search values: the archive ranks by the negated raw score.
    return cls(num_seeds=seeds, seed_states=_seeds(seeds), topk_children=2,
               problem_name="ac1", ac1_ttt_rollouts=True, **options)


def _expand(sampler, parent, raws, step):
    sampler.record_expansion(parent, count=GROUP_SIZE)
    children = [State.make(step, 1.0 / raw, f"{parent.id}-{step}-{index}", raw_score=raw)
                for index, raw in enumerate(raws)]
    sampler.update([(child, parent) for child in children])
    return children


def _run(sampler, steps, seed=0):
    """Deterministic toy search: children land a little below their parent."""
    rng = random.Random(seed)
    batches = []
    for step in range(steps):
        parents = sampler.sample_states(GROUPS, step_idx=step)
        batches.append((parents, [dict(row) for row in sampler.last_picks_info]))
        for parent in parents:
            raw = float(parent.raw_score)
            _expand(sampler, parent,
                    [1.5 + (raw - 1.5) * rng.uniform(0.3, 1.05) for _ in range(4)], step)
    return batches


def _pinned_picks(sampler, count):
    """The pinned rule, written out independently of PUCTSampler._pick_batch."""
    children = sampler._build_children_map()
    blocked, picks = set(), []
    for entry in sampler._ranked_states():
        if entry[2].id in blocked:
            continue
        picks.append(entry[2])
        blocked.update(sampler._full_lineage(entry[2], children))
        if len(picks) >= count:
            break
    return picks


def _related(sampler, first, second):
    return second.id in sampler._full_lineage(first, sampler._build_children_map())


def test_puct_picks_are_unchanged():
    sampler = _sampler(PUCTSampler)
    rng = random.Random(1)
    for step in range(10):
        expected = [state.id for state in _pinned_picks(sampler, GROUPS)]
        parents = sampler.sample_states(GROUPS, step_idx=step)
        assert [state.id for state in parents] == expected
        assert all("puct_fixed_role" not in row for row in sampler.last_picks_info)
        assert sampler.selection_mode == "puct"
        for parent in parents:
            raw = float(parent.raw_score)
            _expand(sampler, parent,
                    [1.5 + (raw - 1.5) * rng.uniform(0.3, 1.05) for _ in range(4)], step)


def test_first_batch_is_every_seed_in_puct_order():
    fixed, pinned = _sampler(), _sampler(PUCTSampler)
    assert ([s.id in fixed._seed_ids for s in fixed.sample_states(GROUPS)] == [True] * GROUPS)
    assert ([fixed._states.index(s) for s in fixed.sample_states(GROUPS)]
            == [pinned._states.index(s) for s in pinned.sample_states(GROUPS)])
    roles = [row["puct_fixed_role"] for row in fixed.last_picks_info]
    assert roles == ["exploit"] * (GROUPS - EXPLORE) + ["explore"] * EXPLORE


def test_second_batch_keeps_every_lineage_where_puct_takes_siblings():
    fixed, pinned = _sampler(), _sampler(PUCTSampler)
    for sampler in (fixed, pinned):
        for index, seed in enumerate(sampler.sample_states(GROUPS, step_idx=0)):
            # The first seed's children beat every other lineage.
            base = 1.51 if index == 0 else 1.60 + 0.01 * index
            _expand(sampler, seed, [base, base + 0.001, base + 0.002], 0)
    fixed_parents = fixed.sample_states(GROUPS, step_idx=1)
    pinned_parents = pinned.sample_states(GROUPS, step_idx=1)
    assert len({_root_id(s) for s in fixed_parents}) == GROUPS
    assert len({_family_id(s) for s in fixed_parents}) == GROUPS
    # topk_children=2: the pinned rule takes both kept children of each parent.
    assert len({_family_id(s) for s in pinned_parents}) == GROUPS // 2


def test_batches_stay_unrelated_full_and_explore_the_least_used_lineages():
    sampler = _sampler()
    for step, (parents, info) in enumerate(_run(sampler, 14)):
        assert len(parents) == GROUPS == len({state.id for state in parents})
        roles = [row["puct_fixed_role"] for row in info]
        assert roles.count("explore") == EXPLORE
        assert "sibling" not in roles
        assert all(row["selection_mode"] == "puct_fixed" for row in info)
        exploit = [s for s, role in zip(parents, roles) if role == "exploit"]
        explore = [s for s, role in zip(parents, roles) if role == "explore"]
        assert len({_family_id(s) for s in exploit if s.parents}) == sum(bool(s.parents) for s in exploit)
        explore_roots = {_root_id(s) for s in explore}
        assert len(explore_roots) == EXPLORE
        assert not explore_roots & {_root_id(s) for s in exploit}
    # Check the final batch against the statistics it was picked from.
    parents = sampler.sample_states(GROUPS, step_idx=14)
    roles = [row["puct_fixed_role"] for row in sampler.last_picks_info]
    for index, first in enumerate(parents):
        assert not any(_related(sampler, first, second) for second in parents[index + 1:])
    picked_roots = {_root_id(s) for s in parents}
    explored = [sampler._n[_root_id(s)] for s, role in zip(parents, roles) if role == "explore"]
    skipped = [sampler._n[seed] for seed in sampler._seed_ids if seed not in picked_roots]
    assert skipped and max(explored) <= min(skipped)
    # Every seed lineage keeps receiving rollouts, not only the best one.
    assert min(sampler._n[seed] for seed in sampler._seed_ids) >= 3 * GROUP_SIZE


def test_explore_offers_each_lineage_best_score():
    sampler = _sampler()
    for index, seed in enumerate(sampler.sample_states(GROUPS, step_idx=0)):
        _expand(sampler, seed, [1.52 + 0.01 * index, 1.9], 0)
    parents = sampler.sample_states(GROUPS, step_idx=1)
    best = {}
    for entry in sampler._ranked_states():
        best.setdefault(_root_id(entry[2]), entry[2].id)
    for state, row in zip(parents, sampler.last_picks_info):
        if row["puct_fixed_role"] == "explore":
            assert state.id == best[_root_id(state)]


def test_single_seed_refills_with_siblings_like_puct():
    fixed, pinned = _sampler(seeds=1), _sampler(PUCTSampler, seeds=1)
    for sampler in (fixed, pinned):
        (seed,) = sampler.sample_states(GROUPS, step_idx=0)
        _expand(sampler, seed, [1.6, 1.7, 1.8], 0)
    parents = fixed.sample_states(GROUPS, step_idx=1)
    assert ([s.raw_score for s in parents]
            == [s.raw_score for s in pinned.sample_states(GROUPS, step_idx=1)] == [1.6, 1.7])
    assert [row["puct_fixed_role"] for row in fixed.last_picks_info] == ["exploit", "sibling"]


def test_one_parent_is_the_best_score():
    sampler = _sampler()
    _run(sampler, 3)
    (parent,) = sampler.sample_states(1, step_idx=3)
    assert parent.id == sampler._ranked_states()[0][2].id
    assert sampler.last_picks_info[0]["puct_fixed_role"] == "exploit"


def test_explored_seed_is_refreshed_and_saved_parents_replay():
    refreshed = []

    def refresh(_rng):
        refreshed.append(len(refreshed))
        return SimpleNamespace(construction=[1.0] * (1000 + len(refreshed)), raw_score=2.0,
                               value=0.5, code="starter", metrics={})

    sampler = _sampler(refresh_seed=refresh)
    seeds = sampler.sample_states(GROUPS, step_idx=0)
    assert len(refreshed) == GROUPS
    # Only the first lineage has children, so later explore slots return to seeds.
    _expand(sampler, seeds[0], [1.6, 1.7], 0)
    for seed in seeds[1:]:
        sampler.record_expansion(seed, count=GROUP_SIZE)
    snapshot = sampler.state_dict()
    parents = sampler.sample_states(GROUPS, step_idx=1)
    picked_seeds = [s for s in parents if s.id in sampler._seed_ids]
    assert len(picked_seeds) == GROUPS - 1 and len(refreshed) == 2 * GROUPS - 1
    assert all(len(s.construction) > 1000 + GROUPS for s in picked_seeds)

    rows = [{"parent_is_seed": s.id in sampler._seed_ids, "seed_construction": s.construction,
             "parent_raw_score": s.raw_score, "parent_reward": s.value} for s in parents]
    restored = _sampler(refresh_seed=refresh)
    restored.load_state_dict(snapshot)
    replayed = restored.sample_states(GROUPS, step_idx=1, saved_parents=rows)
    assert [s.id for s in replayed] == [s.id for s in parents]
    assert [s.construction for s in replayed] == [s.construction for s in parents]
    assert len(refreshed) == 2 * GROUPS - 1


def test_checkpoint_keeps_the_mode_and_exploration_share():
    sampler = _sampler()
    _run(sampler, 4)
    snapshot = sampler.state_dict()
    assert snapshot["selection_mode"] == "puct_fixed"
    assert snapshot["puct_fixed_explore_divisor"] == EXPLORE_DIVISOR

    restored = _sampler()
    restored.load_state_dict(snapshot)
    assert ([s.id for s in restored.sample_states(GROUPS, step_idx=4)]
            == [s.id for s in sampler.sample_states(GROUPS, step_idx=4)])
    assert restored.last_picks_info == sampler.last_picks_info

    for cls, payload, message in (
            (PUCTSampler, snapshot, "uses puct_fixed"),
            (PUCTFixedSampler, _sampler(PUCTSampler).state_dict(), "uses puct"),
            (PUCTFixedSampler, {**snapshot, "puct_fixed_explore_divisor": EXPLORE_DIVISOR + 1},
             "exploration share")):
        try:
            _sampler(cls).load_state_dict(payload)
        except ValueError as error:
            assert message in str(error)
        else:
            raise AssertionError(f"{cls.__name__} accepted a {payload['selection_mode']} checkpoint")


def test_mode_is_selected_by_name_only():
    from config_validation import PARENT_SELECTION_MODES

    assert PARENT_SELECTION_MODES == ("puct", "uct", "puct_fixed")
    assert parent_selection_mode({"parent_selection": "PUCT_FIXED"}) == "puct_fixed"
    assert parent_selection_mode({}) == "puct"
    options = dict(num_seeds=2, problem_name="ac1", ac1_ttt_rollouts=True)
    assert type(make_sampler(parent_selection="puct_fixed", **options)) is PUCTFixedSampler
    assert type(make_sampler(parent_selection="puct", **options)) is PUCTSampler
    assert make_sampler(parent_selection="uct", **options).selection_mode == "uct"
    try:
        make_sampler(parent_selection="puct_fixed", hadamard_diverse_parents=1,
                     num_seeds=2, problem_name="hadamard")
    except ValueError as error:
        assert "puct_fixed" in str(error)
    else:
        raise AssertionError("puct_fixed accepted diverse Hadamard parents")
