"""Prediction metrics: displacement between predicted and observed futures.

:class:`MarginalPredictionSystem` scores each agent's modes on their own (marginal);
:class:`JointPredictionSystem` scores mode ``m`` of every agent of a frame as one world.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from attrs import define, field

from t4perceval.component import MatchStatus
from t4perceval.core.entity import as_entity_path
from t4perceval.descriptors import (
    CLASS_ID,
    EST_INDEX,
    GT_INDEX,
    MATCH_STATUS,
    MODE_CONFIDENCE,
    MODE_VALID,
    POSITION,
    TIME_OFFSET,
    TIMESTEP_VALID,
    WAYPOINTS,
)
from t4perceval.system.metric.base import MetricRow, MetricSystem, in_class

if TYPE_CHECKING:
    from t4perceval.core.descriptor import ComponentDescriptor
    from t4perceval.core.entity import EntityPath
    from t4perceval.core.view import EntityView
    from t4perceval.system.base import SystemContext
    from t4perceval.system.matching.join import MatchJoin
    from t4perceval.typing import NDArrayBool, NDArrayF64, NDArrayI64

__all__ = ("JointPredictionSystem", "MarginalPredictionSystem")


@define(frozen=True, slots=True)
class _Scores:
    """Per-object errors of one class's scored rows.

    Rows whose ground truth has no valid future step are not scored -- nothing happened
    to compare against -- and are left out of every array here.
    """

    ade: NDArrayF64
    fde: NDArrayF64
    misses: NDArrayI64
    elements: NDArrayI64


@define(frozen=True, slots=True)
class _PerMode:
    """Errors of every mode up to the largest ``top_k``, before any ``k`` is applied.

    Modes are in descending confidence order, so the first ``k`` columns are what a single
    ``top_k=k`` would have kept. Only scored rows (a valid ground-truth future) are present.
    """

    ade: NDArrayF64  # (R, K)
    fde: NDArrayF64  # (R, K)
    distances: NDArrayF64  # (R, K, Tg)
    gt_valid: NDArrayBool  # (R, Tg)
    candidates: NDArrayI64  # (R,) modes with real data
    silent: NDArrayBool  # (R,) no mode with real data: scored as standing still


def _as_top_ks(value: int | Iterable[int]) -> tuple[int, ...]:
    if isinstance(value, Iterable):
        return tuple(int(k) for k in value)
    return (int(value),)


def _gather_mask(
    join: MatchJoin,
    view: EntityView,
    descriptor: ComponentDescriptor,
    rows: NDArrayI64,
    shape: tuple[int, ...],
    *,
    estimation: bool,
) -> NDArrayBool:
    """Return a validity mask on ``rows``, all ``True`` when the entity does not carry it."""
    if view.component(descriptor) is None:
        return np.ones(shape, dtype=np.bool_)
    gathered = join.est_component(descriptor) if estimation else join.gt_component(descriptor)
    return gathered[rows] > 0.5


def _interpolate(
    knot_time: NDArrayF64,
    knot_xy: NDArrayF64,
    knot_valid: NDArrayBool,
    query: NDArrayF64,
) -> NDArrayF64:
    """Linearly interpolate each mode's valid knots at the query times.

    Shapes: knots ``(R, M, K)`` / ``(R, M, K, 2)``, queries ``(R, T)``, result
    ``(R, M, T, 2)``. Every mode must have at least one valid knot. A query past the last
    valid knot holds its value, as ``np.interp`` does -- the "penalised, not excused"
    policy for a prediction that ends before the ground truth does.
    """
    # Invalid knots sort to the end; the valid ones keep their (increasing) time order.
    time = np.where(knot_valid, knot_time, np.inf)
    order = np.argsort(time, axis=-1, kind="stable")
    time = np.take_along_axis(time, order, axis=-1)
    xy = np.take_along_axis(knot_xy, order[..., None], axis=-2)
    count = knot_valid.sum(axis=-1)  # (R, M), at least 1

    # How many valid knots lie at or before each query: the bracket is (j - 1, j).
    at_or_before = (time[:, :, :, None] <= query[:, None, None, :]).sum(axis=2)  # (R, M, T)
    last = (count - 1)[:, :, None]
    lo = np.clip(at_or_before - 1, 0, last)
    hi = np.clip(at_or_before, 0, last)

    t_lo = np.take_along_axis(time, lo, axis=-1)
    t_hi = np.take_along_axis(time, hi, axis=-1)
    span = t_hi - t_lo
    weight = np.where(span > 0, (query[:, None, :] - t_lo) / np.where(span > 0, span, 1.0), 0.0)
    weight = np.clip(weight, 0.0, 1.0)[..., None]

    xy_lo = np.take_along_axis(xy, lo[..., None], axis=-2)
    xy_hi = np.take_along_axis(xy, hi[..., None], axis=-2)
    return xy_lo + weight * (xy_hi - xy_lo)


def _validate(top_k: tuple[int, ...], miss_tolerance: float) -> None:
    if not top_k:
        raise ValueError("top_k must hold at least one value")
    if min(top_k) < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}")
    # Each k writes its own entities, so they must be distinct.
    if len(set(top_k)) != len(top_k):
        raise ValueError(f"top_k must hold distinct values, got {top_k}")
    if miss_tolerance <= 0.0:
        raise ValueError(f"miss_tolerance must be positive, got {miss_tolerance}")


@define(frozen=True, slots=True)
class _Errors:
    """Errors of the modes a caller chose, in the order it chose them."""

    distances: NDArrayF64  # (R, K, Tg)
    ade: NDArrayF64  # (R, K)
    fde: NDArrayF64  # (R, K)


@define(frozen=True, slots=True)
class _Futures:
    """The scored rows' ground-truth future and every predicted mode, before any ranking.

    Only rows whose ground truth has a valid future step are present: nothing happened to
    compare the others against.
    """

    rows: NDArrayI64  # (R,) match rows
    gt_xy: NDArrayF64  # (R, Tg, 2)
    gt_valid: NDArrayBool  # (R, Tg)
    gt_time: NDArrayF64  # (R, Tg)
    est_waypoints: NDArrayF64  # (R, M, Te, 3)
    est_time: NDArrayF64  # (R, Te)
    position: NDArrayF64  # (R, 2)
    step_valid: NDArrayBool  # (R, M, Te)
    candidate: NDArrayBool  # (R, M) a valid mode with at least one valid step
    confidence: NDArrayF64  # (R, M)

    @property
    def num_modes(self) -> int:
        return int(self.est_waypoints.shape[1])

    @classmethod
    def of(cls, join: MatchJoin, rows: NDArrayI64) -> _Futures | None:
        """Gather the futures of ``rows``; ``None`` when none has a valid ground truth."""
        gt_waypoints = join.gt_component(WAYPOINTS)[rows]  # (R, 1, Tg, 3)
        num_rows, gt_modes, gt_steps = gt_waypoints.shape[:3]

        # The two masks are independently optional, so a step is valid only when its mode
        # is too -- exactly as on the estimation side.
        gt_valid = (
            _gather_mask(
                join,
                join.ground_truth,
                TIMESTEP_VALID,
                rows,
                (num_rows, gt_modes, gt_steps),
                estimation=False,
            )[:, 0]
            & _gather_mask(
                join,
                join.ground_truth,
                MODE_VALID,
                rows,
                (num_rows, gt_modes),
                estimation=False,
            )[:, :1]
        )
        has_future = gt_valid.any(axis=1)
        if not has_future.any():
            return None

        keep = np.flatnonzero(has_future)
        rows = rows[keep]
        est_waypoints = join.est_component(WAYPOINTS)[rows]  # (R, M, Te, 3)
        num_rows, num_modes, est_steps = est_waypoints.shape[:3]

        step_valid = _gather_mask(
            join,
            join.estimation,
            TIMESTEP_VALID,
            rows,
            (num_rows, num_modes, est_steps),
            estimation=True,
        )
        mode_valid = _gather_mask(
            join,
            join.estimation,
            MODE_VALID,
            rows,
            (num_rows, num_modes),
            estimation=True,
        )
        return cls(
            rows=rows,
            gt_xy=gt_waypoints[keep, 0, :, :2],
            gt_valid=gt_valid[keep],
            gt_time=join.gt_component(TIME_OFFSET)[rows],
            est_waypoints=est_waypoints,
            est_time=join.est_component(TIME_OFFSET)[rows],
            position=join.est_component(POSITION)[rows][:, :2],
            step_valid=step_valid,
            candidate=mode_valid & step_valid.any(axis=2),
            confidence=join.est_component(MODE_CONFIDENCE)[rows],
        )

    def predict(
        self,
        order: NDArrayI64,
        active: NDArrayBool,
        query: NDArrayF64,
        at: NDArrayI64 | slice = slice(None),
    ) -> NDArrayF64:
        """Return the xy of the modes ``order`` picks at the ``query`` times.

        Shapes: ``order`` and ``active`` ``(R, K)``, ``query`` ``(R, T)``, result
        ``(R, K, T, 2)``; ``at`` selects the ``R`` rows, all of them by default. A pick that is
        not ``active`` -- no real data in that mode -- stands still at the current position.
        """
        est_time = self.est_time[at]
        position = self.position[at]
        num_rows, keep = order.shape
        waypoints = np.take_along_axis(self.est_waypoints[at], order[:, :, None, None], axis=1)
        step_valid = (
            np.take_along_axis(self.step_valid[at], order[:, :, None], axis=1) & active[:, :, None]
        )

        knot_time = np.concatenate(
            (np.zeros((num_rows, 1)), est_time),
            axis=1,
        )[:, None, :].repeat(keep, axis=1)  # (R, K, 1 + Te)
        knot_xy = np.concatenate(
            (
                np.broadcast_to(position[:, None, None, :], (num_rows, keep, 1, 2)),
                waypoints[..., :2],
            ),
            axis=2,
        )
        # The current position anchors offset 0 unless a real waypoint already sits there.
        anchor = ~(step_valid & (est_time[:, None, :] == 0)).any(axis=2)
        knot_valid = np.concatenate((anchor[:, :, None], step_valid), axis=2)
        return _interpolate(knot_time, knot_xy, knot_valid, query)

    def errors(self, order: NDArrayI64, active: NDArrayBool) -> _Errors:
        """Return the errors of the modes ``order`` picks, ``(R, K)`` mode indices.

        A pick that is not ``active`` -- no real data in that mode -- is scored as standing
        still at the current position.
        """
        keep = order.shape[1]
        gt_steps = self.gt_valid.shape[1]

        # -- interpolate each kept mode at the ground truth's times ---------------------
        predicted = self.predict(order, active, self.gt_time)  # (R, K, Tg, 2)
        distances = np.linalg.norm(predicted - self.gt_xy[:, None, :, :], axis=-1)

        # -- per-object errors ----------------------------------------------------------
        steps = self.gt_valid.sum(axis=1)  # (R,)
        valid_distances = np.where(self.gt_valid[:, None, :], distances, 0.0)
        ade = valid_distances.sum(axis=2) / steps[:, None]  # (R, K)

        final = gt_steps - 1 - np.argmax(self.gt_valid[:, ::-1], axis=1)  # last valid step
        fde = np.take_along_axis(
            distances,
            final[:, None, None].repeat(keep, axis=1),
            axis=2,
        )[:, :, 0]  # (R, K)
        return _Errors(distances, ade, fde)


@define(slots=True)
class MarginalPredictionSystem(MetricSystem):
    """ADE, FDE and miss rate between predicted trajectories and what happened.

    Only true positives whose classes agree are scored. Each valid ground-truth step is
    compared with the prediction interpolated at the same ``time_offset`` -- held at its
    last point past its horizon -- so ``time_offset`` is required on both sides. Padded
    modes and steps, as marked by ``mode_valid`` / ``timestep_valid``, are never scored.

    ADE and FDE are averaged per object, then over objects. Each value of :attr:`top_k`
    writes its own ``ade{k}``, ``fde{k}`` and ``miss_rate{k}`` under :attr:`target` --
    ``min_ade{k}`` and ``min_fde{k}`` under :attr:`best_of_k` -- all from one interpolation
    pass. Each ends with an all-class row, class ``-1``, scored over every object pooled
    together. See the prediction evaluation guide for the full rules.
    """

    REQUIRES: ClassVar[tuple[ComponentDescriptor, ...]] = (EST_INDEX, GT_INDEX, MATCH_STATUS)
    REQUIRES_ESTIMATION: ClassVar[tuple[ComponentDescriptor, ...]] = (
        CLASS_ID,
        POSITION,
        WAYPOINTS,
        MODE_CONFIDENCE,
        TIME_OFFSET,
    )
    REQUIRES_GROUND_TRUTH: ClassVar[tuple[ComponentDescriptor, ...]] = (
        CLASS_ID,
        WAYPOINTS,
        TIME_OFFSET,
    )
    METRIC_NAME: ClassVar[str] = "prediction/marginal"

    top_k: tuple[int, ...] = field(default=(1, 3, 6), kw_only=True, converter=_as_top_ks)
    """How many modes to score, most confident first; several values share one pass."""

    miss_tolerance: float = field(default=2.0, kw_only=True)
    """A displacement at or above this, in metres, counts as a miss."""

    best_of_k: bool = field(default=False, kw_only=True)
    """Report minADE_k / minFDE_k instead of the mean over the ``top_k`` modes.

    The two minima are taken independently and written as ``min_ade{k}`` / ``min_fde{k}``;
    the miss rate is counted on the minADE mode.
    """

    def __attrs_post_init__(self) -> None:
        super().__attrs_post_init__()
        _validate(self.top_k, self.miss_tolerance)

    @property
    def targets(self) -> tuple[EntityPath, ...]:
        root = as_entity_path(self.target)
        # minADE_k / minFDE_k are other quantities than the mean over modes, so they are
        # named apart; the miss rate keeps its name either way.
        prefix = "min_" if self.best_of_k else ""
        metrics = (f"{prefix}ade", f"{prefix}fde", "miss_rate")
        return tuple(root / f"{metric}{k}" for metric in metrics for k in self.top_k)

    def compute(self, join: MatchJoin, ctx: SystemContext) -> dict[EntityPath, list[MetricRow]]:
        num_k = len(self.top_k)
        targets = self.targets
        ade_targets, fde_targets, miss_targets = (
            targets[:num_k],
            targets[num_k : 2 * num_k],
            targets[2 * num_k :],
        )
        results: dict[EntityPath, list[MetricRow]] = {target: [] for target in targets}

        classes = self.reported_classes(ctx, join)
        if not len(join.matches) or not len(join.estimation) or not len(join.ground_truth):
            for rows in results.values():
                rows.extend((int(c), float("nan"), float("nan"), 0) for c in classes)
            return results

        status = join.match_component(MATCH_STATUS)
        gt_class = join.gt_component(CLASS_ID)
        scored = (status == int(MatchStatus.TP)) & join.is_label_correct()

        gt_classes_all = join.ground_truth.component(CLASS_ID).values

        for class_id in classes:
            rows = np.flatnonzero(scored & in_class(gt_class, class_id))
            num_ground_truth = int(np.count_nonzero(in_class(gt_classes_all, class_id)))
            per_mode = self._per_mode(join, rows) if rows.size else None

            for k, ade_target, fde_target, miss_target in zip(
                self.top_k, ade_targets, fde_targets, miss_targets
            ):
                if per_mode is None:
                    undefined = (int(class_id), float("nan"), float("nan"), num_ground_truth)
                    results[ade_target].append(undefined)
                    results[fde_target].append(undefined)
                    results[miss_target].append(undefined)
                    continue

                scores = self._reduce(per_mode, k)
                results[ade_target].append(
                    (int(class_id), float("nan"), float(scores.ade.mean()), num_ground_truth)
                )
                results[fde_target].append(
                    (int(class_id), float("nan"), float(scores.fde.mean()), num_ground_truth)
                )
                results[miss_target].append(
                    (
                        int(class_id),
                        float("nan"),
                        float(scores.misses.sum() / scores.elements.sum()),
                        num_ground_truth,
                    ),
                )

        return results

    def _per_mode(self, join: MatchJoin, rows: NDArrayI64) -> _PerMode | None:
        """Return the errors of the ``max(top_k)`` most confident modes of ``rows``.

        ``None`` when no row has a valid ground-truth future to compare against.
        """
        futures = _Futures.of(join, rows)
        if futures is None:
            return None

        # Descending and stable; the -inf of a non-candidate sorts it last.
        confidence = np.where(futures.candidate, futures.confidence, -np.inf)
        order = np.argsort(confidence, axis=1, kind="stable")[:, ::-1]
        order = order[:, : min(max(self.top_k), futures.num_modes)]
        # A row with no candidate at all keeps one pick, which then stands still.
        active = np.take_along_axis(futures.candidate, order, axis=1)
        errors = futures.errors(order, active)

        candidates = futures.candidate.sum(axis=1)
        return _PerMode(
            errors.ade,
            errors.fde,
            errors.distances,
            futures.gt_valid,
            candidates,
            candidates == 0,
        )

    def _reduce(self, per_mode: _PerMode, k: int) -> _Scores:
        """Return the per-object errors when the ``k`` most confident modes are scored."""
        keep = min(k, per_mode.ade.shape[1])
        per_mode_ade = per_mode.ade[:, :keep]
        per_mode_fde = per_mode.fde[:, :keep]
        distances = per_mode.distances[:, :keep]
        kept = np.arange(keep)[None, :] < np.minimum(per_mode.candidates, keep)[:, None]
        kept[per_mode.silent, 0] = True

        if self.best_of_k:
            # minADE_k and minFDE_k each take their own best mode; the miss rate keeps its
            # per-step definition and is counted on the minADE mode.
            ade = np.where(kept, per_mode_ade, np.inf).min(axis=1)
            fde = np.where(kept, per_mode_fde, np.inf).min(axis=1)
            best = np.where(kept, per_mode_ade, np.inf).argmin(axis=1)
            kept = np.arange(keep)[None, :] == best[:, None]
        else:
            ade = np.where(kept, per_mode_ade, 0.0).sum(axis=1) / kept.sum(axis=1)
            fde = np.where(kept, per_mode_fde, 0.0).sum(axis=1) / kept.sum(axis=1)

        scored = kept[:, :, None] & per_mode.gt_valid[:, None, :]
        elements = scored.sum(axis=(1, 2))
        misses = (scored & (distances >= self.miss_tolerance)).sum(axis=(1, 2))
        return _Scores(ade, fde, misses.astype(np.int64), elements.astype(np.int64))


def _collided(
    futures: _Futures,
    members: NDArrayI64,
    world: int,
    threshold: float,
) -> NDArrayBool:
    """Return which of one scene's agents come within ``threshold`` of another in ``world``.

    Every pair is compared at each time any agent of the scene predicts, after the present
    and within both agents' horizons -- a prediction is not extended past its last valid
    step here, since parking an agent there would invent collisions. An agent with no real
    data in ``world`` predicts nothing and takes part in no collision.
    """
    count = members.size
    collided = np.zeros(count, dtype=np.bool_)
    active = futures.candidate[members, world]
    step_valid = futures.step_valid[members, world] & active[:, None]  # (n, Te)
    times = futures.est_time[members]  # (n, Te)
    grid = np.unique(times[step_valid])
    grid = grid[grid > 0]
    if count < 2 or not grid.size:
        return collided

    horizon = np.where(step_valid, times, -np.inf).max(axis=1)  # (n,)
    order = np.full((count, 1), world, dtype=np.int64)
    query = np.broadcast_to(grid, (count, grid.size)).astype(np.float64)
    xy = futures.predict(order, active[:, None], query, at=members)[:, 0]  # (n, G, 2)

    covered = (grid[None, :] <= horizon[:, None]) & active[:, None]  # (n, G)
    gaps = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)  # (n, n, G)
    gaps = np.where(covered[:, None] & covered[None, :], gaps, np.inf)
    gaps[np.arange(count), np.arange(count)] = np.inf
    return gaps.min(axis=(1, 2)) < threshold


def _best_joint_mode(
    per_agent: NDArrayF64,
    scene: NDArrayI64,
    agents: NDArrayI64,
    kept: NDArrayBool,
) -> NDArrayI64:
    """Return, per scene, the kept joint mode whose mean over the scene's agents is least.

    Shapes: ``per_agent`` ``(R, K)``, ``scene`` ``(R,)``, ``agents`` and the result ``(S,)``,
    ``kept`` ``(S, K)``.
    """
    scene_mean = np.zeros(kept.shape)
    np.add.at(scene_mean, scene, per_agent)
    scene_mean /= agents[:, None]
    return np.where(kept, scene_mean, np.inf).argmin(axis=1)


def _mean_over_scenes(
    values: NDArrayF64,
    scene: NDArrayI64,
    member: NDArrayBool,
    count: NDArrayF64,
) -> float:
    """Average ``values`` over the members of each scene, then over the scenes holding any."""
    total = np.bincount(scene, weights=np.where(member, values, 0.0), minlength=count.size)
    present = count > 0
    return float((total[present] / count[present]).mean())


@define(slots=True)
class JointPredictionSystem(MetricSystem):
    """Joint (scene-level) minADE, minFDE, miss and collision rates of a multi-agent prediction.

    A joint predictor forecasts one future per mode for *every* agent at once, so mode
    ``m`` of all the agents in a frame is one possible world, and it is right only if it is
    right for all of them together. Each frame of the matching is a scene; its agents are
    the true positives whose classes agree and whose ground truth has a valid future step.
    A joint mode's confidence is the mean ``mode_confidence`` over the agents that offer it,
    and the :attr:`top_k` most confident joint modes are kept, the same ones for every agent
    of the scene.

    Per scene, each joint mode is scored by the mean over its agents. With one entity per
    value of :attr:`top_k` under :attr:`target`:

    - ``min_ade{k}`` / ``min_fde{k}``: the smallest scene-mean ADE / FDE over the kept
      joint modes, each picking its own mode; then the mean over scenes.
    - ``miss_rate{k}``: the fraction of scenes in which some agent's final displacement on
      the minFDE joint mode is at or above :attr:`miss_tolerance`.
    - ``actor_miss_rate{k}``: the fraction of agents, over every scene, whose final
      displacement on their scene's minFDE joint mode is at or above the tolerance.
    - ``collision_rate{k}``: the fraction of scenes in which two agents of the minFDE joint
      mode come closer than :attr:`collision_threshold` at the same time.
    - ``actor_collision_rate{k}``: the fraction of agents, over every scene, that come that
      close to another agent of their scene's minFDE joint mode.

    Collisions compare predictions with each other only, centre to centre, at every time an
    agent of the scene predicts, within both agents' horizons; the ground truth plays no
    part beyond choosing the joint mode.

    The joint mode is always chosen on the whole scene. A class row reads that choice for
    the class's own agents: per scene their mean, then the mean over the scenes they appear
    in; a scene misses -- or collides -- for the class when one of its agents of the class
    does, with an agent of any class. Each list
    ends with the all-class row, class ``-1``. Trajectories are compared in time exactly as
    :class:`MarginalPredictionSystem` compares them; an agent with no real data in a kept
    joint mode is scored as standing still in it.
    """

    REQUIRES: ClassVar[tuple[ComponentDescriptor, ...]] = (EST_INDEX, GT_INDEX, MATCH_STATUS)
    REQUIRES_ESTIMATION: ClassVar[tuple[ComponentDescriptor, ...]] = (
        CLASS_ID,
        POSITION,
        WAYPOINTS,
        MODE_CONFIDENCE,
        TIME_OFFSET,
    )
    REQUIRES_GROUND_TRUTH: ClassVar[tuple[ComponentDescriptor, ...]] = (
        CLASS_ID,
        WAYPOINTS,
        TIME_OFFSET,
    )
    METRIC_NAME: ClassVar[str] = "prediction/joint"

    #: The metrics written for every ``k``, in :attr:`targets` order.
    METRICS: ClassVar[tuple[str, ...]] = (
        "min_ade",
        "min_fde",
        "miss_rate",
        "actor_miss_rate",
        "collision_rate",
        "actor_collision_rate",
    )

    top_k: tuple[int, ...] = field(default=(1, 3, 6), kw_only=True, converter=_as_top_ks)
    """How many joint modes to score, most confident first; several values share one pass."""

    miss_tolerance: float = field(default=2.0, kw_only=True)
    """A final displacement at or above this, in metres, is a miss."""

    collision_threshold: float = field(default=1.0, kw_only=True)
    """Two predicted centres closer than this, in metres, at the same time collide."""

    def __attrs_post_init__(self) -> None:
        super().__attrs_post_init__()
        _validate(self.top_k, self.miss_tolerance)
        if self.collision_threshold <= 0.0:
            raise ValueError(
                f"collision_threshold must be positive, got {self.collision_threshold}"
            )

    @property
    def targets(self) -> tuple[EntityPath, ...]:
        root = as_entity_path(self.target)
        return tuple(root / f"{metric}{k}" for metric in self.METRICS for k in self.top_k)

    def compute(self, join: MatchJoin, ctx: SystemContext) -> dict[EntityPath, list[MetricRow]]:
        targets = self.targets
        num_k = len(self.top_k)
        # targets[metric * num_k + k_index]
        results: dict[EntityPath, list[MetricRow]] = {target: [] for target in targets}

        classes = self.reported_classes(ctx, join)
        if not len(join.matches) or not len(join.estimation) or not len(join.ground_truth):
            for rows in results.values():
                rows.extend((int(c), float("nan"), float("nan"), 0) for c in classes)
            return results

        gt_classes_all = join.ground_truth.component(CLASS_ID).values
        support = {c: int(np.count_nonzero(in_class(gt_classes_all, c))) for c in classes}

        status = join.match_component(MATCH_STATUS)
        scored = (status == int(MatchStatus.TP)) & join.is_label_correct()
        rows = np.flatnonzero(scored)
        futures = _Futures.of(join, rows) if rows.size else None
        if futures is None:
            for rows_out in results.values():
                rows_out.extend((c, float("nan"), float("nan"), support[c]) for c in classes)
            return results

        # -- scenes and their joint modes, most confident first -------------------------
        times = join.matches.times(join.timeline)[futures.rows]
        _, scene = np.unique(times, return_inverse=True)  # (R,) scene of each agent
        scene = scene.reshape(-1)
        num_scenes = int(scene.max()) + 1
        num_modes = futures.num_modes

        offered = np.zeros((num_scenes, num_modes), dtype=np.int64)
        np.add.at(offered, scene, futures.candidate.astype(np.int64))
        confidence_sum = np.zeros((num_scenes, num_modes))
        np.add.at(confidence_sum, scene, np.where(futures.candidate, futures.confidence, 0.0))
        joint_confidence = np.where(offered > 0, confidence_sum / np.maximum(offered, 1), -np.inf)

        # Descending and stable as in the marginal metric; unoffered modes sort last.
        order = np.argsort(joint_confidence, axis=1, kind="stable")[:, ::-1]
        order = order[:, : min(max(self.top_k), num_modes)]  # (S, K)
        candidates = (offered > 0).sum(axis=1)  # (S,)

        agent_order = order[scene]  # (R, K): every agent follows its scene
        active = np.take_along_axis(futures.candidate, agent_order, axis=1)
        errors = futures.errors(agent_order, active)

        agents = np.bincount(scene, minlength=num_scenes)  # (S,), at least 1
        agent_classes = join.gt_component(CLASS_ID)[futures.rows]
        everyone = np.arange(len(futures.rows))
        members = np.split(np.argsort(scene, kind="stable"), np.cumsum(agents)[:-1])
        collisions: dict[tuple[int, int], NDArrayBool] = {}  # (scene, mode) -> (n,)

        for k_index, k in enumerate(self.top_k):
            keep = min(k, order.shape[1])
            # A scene with no joint mode on offer keeps one, in which everyone stands still.
            kept = np.arange(keep)[None, :] < np.maximum(np.minimum(candidates, keep), 1)[:, None]

            best_ade = _best_joint_mode(errors.ade[:, :keep], scene, agents, kept)
            best_fde = _best_joint_mode(errors.fde[:, :keep], scene, agents, kept)
            agent_ade = errors.ade[everyone, best_ade[scene]]
            agent_fde = errors.fde[everyone, best_fde[scene]]
            agent_miss = agent_fde >= self.miss_tolerance

            agent_collided = np.zeros(len(futures.rows), dtype=np.bool_)
            for index, world in enumerate(order[np.arange(num_scenes), best_fde]):
                key = (index, int(world))
                if key not in collisions:
                    collisions[key] = _collided(
                        futures, members[index], int(world), self.collision_threshold
                    )
                agent_collided[members[index]] = collisions[key]

            for class_id in classes:
                member = in_class(agent_classes, class_id)
                if not member.any():
                    undefined = (class_id, float("nan"), float("nan"), support[class_id])
                    for metric in range(len(self.METRICS)):
                        results[targets[metric * num_k + k_index]].append(undefined)
                    continue

                count = np.bincount(scene, weights=member, minlength=num_scenes)
                present = count > 0

                missed = np.bincount(scene, weights=agent_miss & member, minlength=num_scenes)
                hit = np.bincount(scene, weights=agent_collided & member, minlength=num_scenes)
                values = (
                    _mean_over_scenes(agent_ade, scene, member, count),
                    _mean_over_scenes(agent_fde, scene, member, count),
                    float((missed[present] > 0).mean()),
                    float(agent_miss[member].mean()),
                    float((hit[present] > 0).mean()),
                    float(agent_collided[member].mean()),
                )
                for metric, value in enumerate(values):
                    results[targets[metric * num_k + k_index]].append(
                        (class_id, float("nan"), value, support[class_id])
                    )

        return results
