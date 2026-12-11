"""Joint prediction metrics: scene-level minADE, minFDE and miss rates."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from t4perceval import (
    FRAME,
    LabelRegistry,
    MetricValues,
    Predictions3D,
    Store,
    TimePoint,
    TimeRange,
)
from t4perceval.component import ALL_CLASSES
from t4perceval.system import (
    CenterDistanceMatchingSystem,
    JointPredictionSystem,
    MarginalPredictionSystem,
    Pipeline,
    SystemContext,
)

EST = "/estimation/objects"
GT = "/ground_truth/objects"

#: Every agent is sampled 0.1, 0.2 and 0.3 s ahead.
TIME_OFFSET = [100_000_000, 200_000_000, 300_000_000]

#: Agents sit this far apart along x, so the matcher pairs each with its own estimate.
SPACING = 50.0


def agents(
    labels: LabelRegistry,
    lateral: Sequence[Sequence[float]],
    confidences: Sequence[Sequence[float]] | None = None,
    *,
    names: Sequence[str] | None = None,
    dx: float = 0.0,
    mode_valid: Sequence[Sequence[bool]] | None = None,
) -> Predictions3D:
    """Agents ``i`` at ``x = i * SPACING`` driving straight ahead, 1 m per 0.1 s.

    ``lateral[i][m]`` is how far mode ``m`` of agent ``i`` stays off that line: its ADE and
    its FDE alike. A ground truth is one mode with ``lateral`` 0.
    """
    count, modes = len(lateral), len(lateral[0])
    xs = [i * SPACING for i in range(count)]
    waypoints = np.asarray(
        [[[[x + s, y, 0.0] for s in (1.0, 2.0, 3.0)] for y in row] for x, row in zip(xs, lateral)]
    )
    optional = {}
    if mode_valid is not None:
        optional["mode_valid"] = np.asarray(mode_valid, dtype=np.bool_)
    return Predictions3D(
        position=[[x + dx, 0.0, 0.0] for x in xs],
        quaternion=[[0.0, 0.0, 0.0, 1.0]] * count,
        size=[[2.0, 4.0, 2.0]] * count,
        class_id=labels.encode(list(names or ["car"] * count)),
        confidence=[0.9] * count,
        instance_id=list(range(count)),
        waypoints=waypoints,
        mode_confidence=np.asarray(confidences or [[1.0 / modes] * modes] * count),
        time_offset=np.asarray([TIME_OFFSET] * count, dtype=np.int64),
        **optional,
    )


def log_scene(
    store: Store,
    labels: LabelRegistry,
    frame: int,
    lateral: Sequence[Sequence[float]],
    confidences: Sequence[Sequence[float]] | None = None,
    **options: object,
) -> None:
    names = options.get("names")
    store.log(
        GT,
        agents(labels, [[0.0]] * len(lateral), names=names),  # type: ignore[arg-type]
        at=TimePoint.at(frame=frame),
        frame_id="base_link",
    )
    store.log(
        EST,
        agents(labels, lateral, confidences, dx=0.05, **options),  # type: ignore[arg-type]
        at=TimePoint.at(frame=frame),
        frame_id="base_link",
    )


def run(
    store: Store, labels: LabelRegistry, *systems_params: dict[str, object]
) -> dict[str, MetricValues]:
    """Run one joint system (and any marginal ones) and read every target by name."""
    match = CenterDistanceMatchingSystem.between(EST, GT, threshold=1.0)
    systems = [
        JointPredictionSystem.on(match.target, EST, GT, **params) for params in systems_params
    ]
    Pipeline([match, *systems]).run(
        SystemContext(store, FRAME, labels=labels), TimeRange.everything()
    )
    return {
        target.name: store.range(
            target, timeline=FRAME, time_range=TimeRange.everything()
        ).materialize(MetricValues)
        for system in systems
        for target in system.targets
    }


def score(
    labels: LabelRegistry,
    lateral: Sequence[Sequence[float]],
    confidences: Sequence[Sequence[float]] | None = None,
    *,
    mode_valid: Sequence[Sequence[bool]] | None = None,
    **params: object,
) -> dict[str, MetricValues]:
    """Score one scene; ``params`` go to the system, ``top_k`` defaulting to every mode."""
    store = Store()
    log_scene(store, labels, 0, lateral, confidences, mode_valid=mode_valid)
    params.setdefault("top_k", len(lateral[0]))
    return run(store, labels, params)


#: Mode 0 is right for agent 0 and 4 m off for agent 1; mode 1 the other way around.
CROSSED = [[0.0, 4.0], [4.0, 0.0]]


class TestTargets:
    def test_writes_one_entity_per_metric_and_k(self) -> None:
        metric = JointPredictionSystem.on("/m", EST, GT, top_k=(1, 6))
        assert [t.name for t in metric.targets] == [
            "min_ade1",
            "min_ade6",
            "min_fde1",
            "min_fde6",
            "miss_rate1",
            "miss_rate6",
            "actor_miss_rate1",
            "actor_miss_rate6",
            "collision_rate1",
            "collision_rate6",
            "actor_collision_rate1",
            "actor_collision_rate6",
        ]
        assert str(metric.target) == "/metrics/prediction/joint"

    @pytest.mark.parametrize(
        "params",
        [
            {"top_k": 0},
            {"top_k": ()},
            {"top_k": (2, 2)},
            {"miss_tolerance": 0.0},
            {"collision_threshold": 0.0},
        ],
    )
    def test_rejects_bad_parameters(self, params: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            JointPredictionSystem.on("/m", EST, GT, **params)


class TestJointness:
    def test_a_world_must_be_right_for_every_agent(self, labels: LabelRegistry) -> None:
        """Each agent has a perfect mode, but no mode is perfect for both."""
        values = score(labels, CROSSED)
        assert values["min_ade2"].aggregate == pytest.approx(2.0)
        assert values["min_fde2"].aggregate == pytest.approx(2.0)

    def test_marginal_best_of_k_would_score_it_perfect(self, labels: LabelRegistry) -> None:
        store = Store()
        log_scene(store, labels, 0, CROSSED)
        match = CenterDistanceMatchingSystem.between(EST, GT, threshold=1.0)
        marginal = MarginalPredictionSystem.on(match.target, EST, GT, top_k=2, best_of_k=True)
        Pipeline([match, marginal]).run(
            SystemContext(store, FRAME, labels=labels), TimeRange.everything()
        )
        ade = store.range(
            marginal.targets[0], timeline=FRAME, time_range=TimeRange.everything()
        ).materialize(MetricValues)
        assert ade.aggregate == pytest.approx(0.0)

    def test_a_shared_right_world_scores_zero(self, labels: LabelRegistry) -> None:
        values = score(labels, [[3.0, 0.0], [3.0, 0.0]])
        assert values["min_ade2"].aggregate == pytest.approx(0.0)
        assert values["miss_rate2"].aggregate == pytest.approx(0.0)

    def test_one_agent_per_scene_matches_marginal_best_of_k(self, labels: LabelRegistry) -> None:
        lateral, confidences = [[1.0, 3.0, 0.5]], [[0.5, 0.3, 0.2]]
        store = Store()
        log_scene(store, labels, 0, lateral, confidences)
        match = CenterDistanceMatchingSystem.between(EST, GT, threshold=1.0)
        joint = JointPredictionSystem.on(match.target, EST, GT, top_k=(1, 2, 3))
        marginal = MarginalPredictionSystem.on(
            match.target, EST, GT, top_k=(1, 2, 3), best_of_k=True
        )
        Pipeline([match, joint, marginal]).run(
            SystemContext(store, FRAME, labels=labels), TimeRange.everything()
        )

        def read(path: object) -> float:
            return (
                store.range(path, timeline=FRAME, time_range=TimeRange.everything())
                .materialize(MetricValues)
                .aggregate
            )

        for j, m in zip(joint.targets[:6], marginal.targets[:6]):
            assert j.name == m.name
            assert read(j) == pytest.approx(read(m))


class TestRanking:
    def test_top_k_keeps_the_most_confident_joint_modes(self, labels: LabelRegistry) -> None:
        values = score(labels, [[3.0, 0.0], [3.0, 0.0]], [[0.6, 0.4], [0.6, 0.4]], top_k=(1, 2))
        assert values["min_ade1"].aggregate == pytest.approx(3.0)
        assert values["min_ade2"].aggregate == pytest.approx(0.0)

    def test_joint_confidence_is_the_mean_over_agents(self, labels: LabelRegistry) -> None:
        """Mode 1 averages 0.55 against mode 0's 0.45, though agent 0 prefers mode 0."""
        values = score(labels, [[3.0, 0.0], [3.0, 0.0]], [[0.6, 0.4], [0.3, 0.7]], top_k=1)
        assert values["min_ade1"].aggregate == pytest.approx(0.0)

    def test_an_agent_without_the_mode_stands_still_in_it(self, labels: LabelRegistry) -> None:
        """Agent 1 does not offer mode 0: held at its current position, 1, 2 and 3 m short."""
        values = score(
            labels,
            [[0.0, 9.0], [0.0, 9.0]],
            [[0.9, 0.1], [0.9, 0.1]],
            top_k=1,
            mode_valid=[[True, True], [False, True]],
        )
        # Agent 0 is perfect; agent 1, standing 0.05 m ahead, misses by 0.95, 1.95, 2.95 m.
        assert values["min_ade1"].aggregate == pytest.approx((0.0 + 1.95) / 2)
        assert values["min_fde1"].aggregate == pytest.approx((0.0 + 2.95) / 2)


class TestMissRates:
    def test_one_agent_missing_misses_the_scene(self, labels: LabelRegistry) -> None:
        values = score(labels, [[0.0], [2.5], [0.0], [0.0]], top_k=1)
        assert values["miss_rate1"].aggregate == pytest.approx(1.0)
        assert values["actor_miss_rate1"].aggregate == pytest.approx(0.25)

    def test_misses_are_read_on_the_min_fde_world(self, labels: LabelRegistry) -> None:
        """The scene misses exactly when the agent's mean-FDE-best world leaves one out."""
        values = score(labels, [[0.0, 1.5], [2.5, 1.5]])
        assert values["min_fde2"].aggregate == pytest.approx(1.25)
        assert values["miss_rate2"].aggregate == pytest.approx(1.0)
        values = score(labels, [[0.0, 1.5], [3.5, 1.5]])
        assert values["min_fde2"].aggregate == pytest.approx(1.5)
        assert values["miss_rate2"].aggregate == pytest.approx(0.0)


class TestScenes:
    def test_each_frame_is_a_scene_and_scenes_weigh_the_same(
        self,
        labels: LabelRegistry,
    ) -> None:
        """One lone agent 3 m off, then two perfect ones: (3 + 0) / 2, not 3 / 3."""
        store = Store()
        log_scene(store, labels, 0, [[3.0]])
        log_scene(store, labels, 1, [[0.0], [0.0]])
        values = run(store, labels, {"top_k": 1})
        assert values["min_ade1"].aggregate == pytest.approx(1.5)
        assert values["miss_rate1"].aggregate == pytest.approx(0.5)
        assert values["actor_miss_rate1"].aggregate == pytest.approx(1 / 3)

    def test_frames_never_share_a_joint_mode(self, labels: LabelRegistry) -> None:
        """Mode 0 is right in frame 0 and mode 1 in frame 1: each picks its own."""
        store = Store()
        log_scene(store, labels, 0, [[0.0, 4.0]])
        log_scene(store, labels, 1, [[4.0, 0.0]])
        values = run(store, labels, {"top_k": 2})
        assert values["min_ade2"].aggregate == pytest.approx(0.0)


class TestClasses:
    def test_classes_read_the_scenes_choice(self, labels: LabelRegistry) -> None:
        """The scene picks mode 0 (1 + 0 + 0 against 0 + 4 + 4); the truck is read on it."""
        store = Store()
        log_scene(
            store,
            labels,
            0,
            [[1.0, 0.0], [0.0, 4.0], [0.0, 4.0]],
            names=["truck", "car", "car"],
        )
        values = run(store, labels, {"top_k": 2})
        ade = values["min_ade2"]
        assert ade.of_class(labels.class_id("truck")) == pytest.approx(1.0)
        assert ade.of_class(labels.class_id("car")) == pytest.approx(0.0)
        assert ade.aggregate == pytest.approx(1 / 3)
        assert ade.support.values[-1] == 3

    def test_a_class_with_no_agent_is_undefined(self, labels: LabelRegistry) -> None:
        values = score(labels, [[0.0]], top_k=1)
        ade = values["min_ade1"]
        assert np.isnan(ade.of_class(labels.class_id("truck")))
        assert ade.aggregate == pytest.approx(0.0)


class TestEdges:
    def test_an_empty_store_yields_undefined_rows(self, labels: LabelRegistry) -> None:
        metric = JointPredictionSystem.on("/matching/center_distance", EST, GT)
        store = Store()
        Pipeline([metric]).run(SystemContext(store, FRAME, labels=labels), TimeRange.everything())

        for target in metric.targets:
            row = store.range(
                target, timeline=FRAME, time_range=TimeRange.everything()
            ).materialize(MetricValues)
            assert np.isnan(row.value.values).all()
            assert row.class_id.values.tolist() == [0, 1, 2, ALL_CLASSES]

    def test_an_unmatched_agent_is_not_part_of_the_scene(self, labels: LabelRegistry) -> None:
        store = Store()
        log_scene(store, labels, 0, [[0.0]])
        store.log(
            GT,
            agents(labels, [[0.0], [0.0]]),
            at=TimePoint.at(frame=1),
            frame_id="base_link",
        )
        store.log(
            EST, agents(labels, [[0.0]], dx=0.05), at=TimePoint.at(frame=1), frame_id="base_link"
        )
        values = run(store, labels, {"top_k": 1})
        assert values["min_ade1"].aggregate == pytest.approx(0.0)
        assert values["min_ade1"].support.values[-1] == 3


def paths(
    labels: LabelRegistry,
    positions: Sequence[Sequence[float]],
    est: Sequence[Sequence[Sequence[Sequence[float]]]],
    *,
    confidences: Sequence[Sequence[float]] | None = None,
    names: Sequence[str] | None = None,
    est_times: Sequence[Sequence[int]] | None = None,
    timestep_valid: Sequence[Sequence[Sequence[bool]]] | None = None,
    mode_valid: Sequence[Sequence[bool]] | None = None,
    **params: object,
) -> dict[str, MetricValues]:
    """Score one scene of agents at ``positions`` whose modes follow ``est[i][m]``, xy.

    Each ground truth follows its agent's mode 0 exactly, so mode 0 is the minFDE world
    unless a test says otherwise.
    """
    count = len(positions)
    est_xy = np.asarray(est, dtype=np.float64)  # (n, M, T, 2)
    modes, steps = est_xy.shape[1:3]
    times = np.asarray(est_times or [[STEP * (i + 1) for i in range(steps)]] * count)
    pad = np.zeros(est_xy.shape[:3] + (1,))

    def batch(xy: np.ndarray, dx: float, **optional: object) -> Predictions3D:
        return Predictions3D(
            position=[[x + dx, y, 0.0] for x, y in positions],
            quaternion=[[0.0, 0.0, 0.0, 1.0]] * count,
            size=[[2.0, 4.0, 2.0]] * count,
            class_id=labels.encode(list(names or ["car"] * count)),
            confidence=[0.9] * count,
            instance_id=list(range(count)),
            time_offset=times,
            **optional,  # type: ignore[arg-type]
        )

    optional: dict[str, object] = {}
    if timestep_valid is not None:
        optional["timestep_valid"] = np.asarray(timestep_valid, dtype=np.bool_)
    if mode_valid is not None:
        optional["mode_valid"] = np.asarray(mode_valid, dtype=np.bool_)
    store = Store()
    store.log(
        GT,
        batch(
            est_xy,
            0.0,
            waypoints=np.concatenate((est_xy, pad), axis=-1)[:, :1],
            mode_confidence=np.ones((count, 1)),
        ),
        at=TimePoint.at(frame=0),
        frame_id="base_link",
    )
    store.log(
        EST,
        batch(
            est_xy,
            0.0,
            waypoints=np.concatenate((est_xy, pad), axis=-1),
            mode_confidence=np.asarray(confidences or [[1.0 / modes] * modes] * count),
            **optional,
        ),
        at=TimePoint.at(frame=0),
        frame_id="base_link",
    )
    params.setdefault("top_k", modes)
    return run(store, labels, params)


STEP = 100_000_000

#: A drives +x from the origin; B drives -x from x = 4: they meet at x = 2 at 0.2 s.
HEAD_ON = [
    [[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]],
    [[[3.0, 0.0], [2.0, 0.0], [1.0, 0.0]]],
]

#: A drives +x; B drives +y towards A's line, reaching it after A has passed: 1 m apart at best.
NEAR_MISS = [
    [[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]],
    [[[2.0, -2.0], [2.0, -1.0], [2.0, 0.0]]],
]


class TestCollisions:
    def test_agents_meeting_collide(self, labels: LabelRegistry) -> None:
        values = paths(labels, [(0.0, 0.0), (4.0, 0.0)], HEAD_ON)
        assert values["collision_rate1"].aggregate == pytest.approx(1.0)
        assert values["actor_collision_rate1"].aggregate == pytest.approx(1.0)

    def test_crossing_paths_at_other_times_do_not(self, labels: LabelRegistry) -> None:
        values = paths(labels, [(0.0, 0.0), (2.0, -3.0)], NEAR_MISS)
        assert values["collision_rate1"].aggregate == pytest.approx(0.0)

    def test_the_threshold_is_strict(self, labels: LabelRegistry) -> None:
        """The near miss closes to exactly 1 m: not a collision at 1 m, one at 1.01 m."""
        values = paths(labels, [(0.0, 0.0), (2.0, -3.0)], NEAR_MISS, collision_threshold=1.01)
        assert values["collision_rate1"].aggregate == pytest.approx(1.0)

    def test_a_lone_agent_never_collides(self, labels: LabelRegistry) -> None:
        values = paths(labels, [(0.0, 0.0)], HEAD_ON[:1])
        assert values["collision_rate1"].aggregate == pytest.approx(0.0)
        assert values["actor_collision_rate1"].aggregate == pytest.approx(0.0)

    def test_one_pair_of_three_colliding(self, labels: LabelRegistry) -> None:
        far = [[[1.0, 20.0], [2.0, 20.0], [3.0, 20.0]]]
        values = paths(labels, [(0.0, 0.0), (4.0, 0.0), (0.0, 20.0)], [*HEAD_ON, far])
        assert values["collision_rate1"].aggregate == pytest.approx(1.0)
        assert values["actor_collision_rate1"].aggregate == pytest.approx(2 / 3)

    def test_read_on_the_min_fde_world(self, labels: LabelRegistry) -> None:
        """Mode 0 is right and collision-free; mode 1 drives B into A but is more confident."""
        crash = [[2.0, 0.0], [1.5, 0.0], [1.0, 0.0]]
        est = [
            [HEAD_ON[0][0], HEAD_ON[0][0]],
            [[[3.0, 5.0], [2.0, 5.0], [1.0, 5.0]], crash],
        ]
        positions = [(0.0, 0.0), (4.0, 5.0)]
        confidences = [[0.2, 0.8], [0.2, 0.8]]
        values = paths(labels, positions, est, confidences=confidences, top_k=(1, 2))
        assert values["collision_rate1"].aggregate == pytest.approx(1.0)  # only mode 1 kept
        assert values["collision_rate2"].aggregate == pytest.approx(0.0)  # mode 0 is minFDE

    def test_a_prediction_is_not_extended_past_its_horizon(
        self,
        labels: LabelRegistry,
    ) -> None:
        """A stops predicting at 0.1 s at x = 1; B reaches x = 1 only at 0.3 s."""
        valid = [[[True, False, False]], [[True, True, True]]]
        values = paths(labels, [(0.0, 0.0), (4.0, 0.0)], HEAD_ON, timestep_valid=valid)
        assert values["collision_rate1"].aggregate == pytest.approx(0.0)

    def test_an_agent_without_the_world_takes_no_part(self, labels: LabelRegistry) -> None:
        values = paths(
            labels,
            [(0.0, 0.0), (4.0, 0.0)],
            HEAD_ON,
            mode_valid=[[True], [False]],
        )
        assert values["collision_rate1"].aggregate == pytest.approx(0.0)

    def test_different_sampling_is_compared_at_shared_times(
        self,
        labels: LabelRegistry,
    ) -> None:
        """B is sampled every 0.15 s; interpolated at A's 0.2 s, both sit at x = 2."""
        est = [
            [[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]],
            [[[2.5, 0.0], [1.0, 0.0], [-0.5, 0.0]]],
        ]
        times = [[STEP, 2 * STEP, 3 * STEP], [150_000_000, 300_000_000, 450_000_000]]
        values = paths(labels, [(0.0, 0.0), (4.0, 0.0)], est, est_times=times)
        assert values["collision_rate1"].aggregate == pytest.approx(1.0)

    def test_classes_collide_with_any_class(self, labels: LabelRegistry) -> None:
        values = paths(labels, [(0.0, 0.0), (4.0, 0.0)], HEAD_ON, names=["car", "truck"])
        rate = values["collision_rate1"]
        assert rate.of_class(labels.class_id("car")) == pytest.approx(1.0)
        assert rate.of_class(labels.class_id("truck")) == pytest.approx(1.0)
        assert np.isnan(rate.of_class(labels.class_id("pedestrian")))
