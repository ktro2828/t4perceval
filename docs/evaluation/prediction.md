# Prediction

Comparing predicted future trajectories against what actually happened.

## Overview

A prediction evaluation is a tracking evaluation whose objects also carry **multi-modal future
waypoints**. The current pose is matched as usual, and the metric then compares each estimate's
predicted futures against the ground-truth future.

```text
/ground_truth/objects ─┐                                    ┌──▶ MarginalPredictionSystem
                       ├──▶ matcher (on the current pose) ──┤     └─▶ ADE / FDE / miss rate
/estimation/objects  ──┘                                    └──▶ JointPredictionSystem
                                                                  └─▶ joint minADE / minFDE / miss and collision rates
```

## Inputs

### Ground truth

The ground truth is **single-mode**: the one future that happened.

```python
import numpy as np
from t4perceval import Predictions3D

Predictions3D(
    position=[[0.0, 0.0, 0.0]],
    quaternion=[[0.0, 0.0, 0.0, 1.0]],
    size=[[2.0, 4.0, 2.0]],
    class_id=labels.encode(["car"]),
    confidence=[1.0],
    instance_id=[1],
    waypoints=np.asarray([[[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]]]),  # (1, 1, 3, 3)
    mode_confidence=np.asarray([[1.0]]),  # (1, 1)
    time_offset=np.asarray([[100, 200, 300]]) * 1_000_000,  # (1, 3) ns: 0.1, 0.2, 0.3 s ahead
)
```

### Estimation

Same archetype with `M > 1` modes and a confidence per mode:

```python
Predictions3D(
    ...,
    waypoints=np.asarray(
        [
            [
                [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],  # mode 0
                [[1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [3.0, 3.0, 0.0]],  # mode 1
            ]
        ]
    ),  # (1, 2, 3, 3)
    mode_confidence=np.asarray([[0.7, 0.3]]),  # (1, 2)
    time_offset=np.asarray([[100, 200, 300]]) * 1_000_000,  # (1, 3); both modes share it
)
```

The T4 importer produces this shape from
`ImportOptions(entity_root="/ground_truth", kind_3d="predictions", future_seconds=3.0)`.

## Required components

```text
Predictions3D
├── position          required   the current 3D centre
├── quaternion        required
├── size              required
├── class_id          required
├── confidence        required
├── instance_id       required
├── waypoints         required   (N, M, T, 3) f64 -- objects, modes, timesteps, xyz
└── mode_confidence   required   (N, M)      f64 in [0, 1]
```

`M` and `T` are fixed within one instance; shorter trajectories are padded and masked.

## Optional components

| Component        | Shape       | Meaning                                       |
| :--------------- | :---------- | :-------------------------------------------- |
| `velocity`       | `(N, 3)`    | current velocity                              |
| `mode_valid`     | `(N, M)`    | which modes carry real data                   |
| `timestep_valid` | `(N, M, T)` | which timesteps of which mode carry real data |
| `time_offset`    | `(N, T)`    | nanoseconds from now, strictly increasing     |

`time_offset` is optional for the archetype but **required by `MarginalPredictionSystem`** on both
sides: the metric compares trajectories in time, and without a time axis there is nothing to compare
them at. Both importers write it. Absent masks mean every mode and timestep is real.

### How the metric reads them

```text
ground truth   t:  0.1   0.2   0.3   0.4 (invalid)          scored at its valid times only
estimation     t:  0 ─────────── 0.5 ─────────── 1.0        interpolated at 0.1, 0.2, 0.3
                   ↑ current position anchors t = 0
```

- **Time, not index.** Each valid ground-truth step is scored against the prediction linearly
  interpolated at the same `time_offset`; the estimation's current `position` is the point at
  `t = 0`. A prediction sampled every 0.5 s and a ground truth sampled at the dataset's own rate are
  therefore compared correctly.
- **A prediction that ends early** is held at its last valid point beyond its horizon -- predicting
  less far ahead is penalised, not excused.
- **Estimation masks.** Only modes with `mode_valid` and at least one valid timestep compete for
  `top_k` and for `best_of_k`; invalid timesteps are interpolated across. An estimation with no
  valid mode is scored as standing still at its position.
- **Ground-truth masks.** A step is valid only if both its `timestep_valid` and its mode's
  `mode_valid` say so. Invalid steps are not scored, FDE is taken at the last valid one, and an
  object with no valid future step is left out -- its class can report `NaN` while `support` still
  counts it.

## Filtering

Everything in [Filtering](../user-guide/filtering.md) applies to the current pose. There is no
filter over the trajectory columns; write a [custom one](../recipes/custom-filter.md) over
`WAYPOINTS` if you need it.

## Matching

The matcher runs on the current pose, not on the trajectories:

```python
from t4perceval.system import CenterDistanceMatchingSystem

CenterDistanceMatchingSystem.between("/estimation/objects", "/ground_truth/objects", threshold=1.0)
```

Only pairs that are true positives **and** agree on class are scored by the metric.

## Metrics

```python
from t4perceval.system import MarginalPredictionSystem

displacement = MarginalPredictionSystem.on(
    matcher.target,
    "/estimation/objects",
    "/ground_truth/objects",
    top_k=(1, 3),
    miss_tolerance=2.0,
)
[t.name for t in displacement.targets]
# ['ade1', 'ade3', 'fde1', 'fde3', 'miss_rate1', 'miss_rate3']
```

Each value of `top_k` writes its own `ade{k}`, `fde{k}` and `miss_rate{k}` under
`/metrics/prediction/marginal`. The trajectories are interpolated once, at the largest k, and every
smaller k scores the first k of those modes -- so several values in one system cost about as much as
one.

| Parameter        |     Default | Meaning                                                               |
| :--------------- | ----------: | :-------------------------------------------------------------------- |
| `top_k`          | `(1, 3, 6)` | keep this many modes, highest `mode_confidence` first; one or several |
| `miss_tolerance` |         2.0 | a displacement at or above this counts as a miss                      |
| `best_of_k`      |     `False` | report minADE_k / minFDE_k instead of the average over the kept modes |

Displacement is measured in **xy only**. What each metric reports, over the kept modes:

| Metric      | Definition                                                                         |
| :---------- | :--------------------------------------------------------------------------------- |
| `ade`       | per object, the mean over kept modes × valid steps; then the mean over objects     |
| `fde`       | per object, the mean over kept modes at the **last valid** step; then over objects |
| `miss_rate` | fraction of all scored (object, mode, step) distances ≥ `miss_tolerance`           |

With `best_of_k=True`, `ade` and `fde` are instead the **smallest** per-object ADE and,
independently, the smallest per-object FDE over the kept modes -- the usual minADE_k / minFDE_k, as
nuScenes and Waymo define them -- and are written as `min_ade{k}` / `min_fde{k}`, so they are never
mistaken for the mean. `miss_rate{k}` keeps its name and is then counted on the minADE mode. To score only the
most confident mode, use `top_k=1`.

## Joint prediction

`MarginalPredictionSystem` is **marginal**: it scores each agent's modes on their own, so the best
mode of one car and the best mode of another can be different worlds -- one where the first yields
and one where the second does. A **joint** predictor forecasts the whole scene at once, and
`JointPredictionSystem` scores it as such: mode `m` of every agent of a frame is one future, right
only if it is right for all of them.

```python
from t4perceval.system import JointPredictionSystem

joint = JointPredictionSystem.on(
    matcher.target,
    "/estimation/objects",
    "/ground_truth/objects",
    top_k=(1, 6),
    miss_tolerance=2.0,
    collision_threshold=1.0,
)
[t.name for t in joint.targets]
# ['min_ade1', 'min_ade6', 'min_fde1', 'min_fde6',
#  'miss_rate1', 'miss_rate6', 'actor_miss_rate1', 'actor_miss_rate6',
#  'collision_rate1', 'collision_rate6', 'actor_collision_rate1', 'actor_collision_rate6']
```

The inputs, the required components and the matching are the ones above. What changes:

- **A scene is a frame.** Its agents are the true positives whose classes agree and whose ground
  truth has a valid future step -- the same objects the marginal metric scores.
- **Joint modes share one rank.** The confidence of joint mode `m` is the mean `mode_confidence` of
  the scene's agents that offer it (a joint model usually writes the same value on every agent), and
  the `top_k` most confident are kept for every agent alike. An agent with no real data in a kept
  joint mode is scored as standing still in it.
- **Trajectories** are compared in time, interpolated and masked exactly as described above.

For each `k`, a joint mode is scored by the **mean over the scene's agents**:

| Metric                    | Definition                                                                                               |
| :------------------------ | :------------------------------------------------------------------------------------------------------- |
| `min_ade{k}`              | per scene, the least mean ADE over the kept joint modes; then the mean over scenes                       |
| `min_fde{k}`              | per scene, the least mean FDE over the kept joint modes, picked independently; then the mean over scenes |
| `miss_rate{k}`            | fraction of scenes in which some agent's FDE on the minFDE joint mode is ≥ `miss_tolerance`              |
| `actor_miss_rate{k}`      | fraction of agents, over every scene, whose FDE on their scene's minFDE joint mode is ≥ `miss_tolerance` |
| `collision_rate{k}`       | fraction of scenes in which two agents of the minFDE joint mode come closer than `collision_threshold`   |
| `actor_collision_rate{k}` | fraction of agents, over every scene, that come that close to another agent of the minFDE joint mode     |

Scenes weigh the same whatever their number of agents. With one agent per scene, `min_ade{k}` and
`min_fde{k}` equal the marginal ones with `best_of_k=True`, and nothing can collide.

**Collisions** test whether a joint mode is a world that can happen at all, so they compare the
predictions with each other and never with the ground truth, which only chooses the joint mode.
Two agents collide when their predicted **centres** are closer than `collision_threshold` (1.0 m,
strictly) at the same time. Every pair is compared at each time any agent of the scene predicts --
the other agent is interpolated there -- after the present and within both agents' horizons: unlike
the displacement errors, a prediction is not held past its last valid step, since parking an agent
there would invent collisions. An agent with no real data in the joint mode takes part in no
collision. Box extents and headings are ignored.

The per-world quantities match `compute_world_ade`, `compute_world_fde`, `compute_world_misses` and
`compute_world_collisions` of the Argoverse 2 API for scenes sampled on one time grid. How one world
is chosen per scene -- each of minADE and minFDE on its own, the miss and collision rates on the
minFDE world -- is this package's definition; see [Metric divergences](metric-divergences.md).

**Class rows.** The joint mode is always chosen on the whole scene, never per class. A class's row
reads that choice for the class's own agents: per scene their mean, then the mean over the scenes
they appear in; a scene misses -- or collides -- for the class when one of its agents of the class
does, a collision being with an agent of any class. A class
with no scored agent reports `NaN`; `support` counts its ground truth, as everywhere else.

## Complete example

```python
import numpy as np
from t4perceval import (
    FRAME,
    LabelRegistry,
    MetricValues,
    Predictions3D,
    Store,
    TimePoint,
    TimeRange,
)
from t4perceval.system import (
    CenterDistanceMatchingSystem,
    MarginalPredictionSystem,
    Pipeline,
    SystemContext,
)

labels = LabelRegistry.from_names(["car"])
store = Store()


def prediction(x, waypoints, confidences):
    return Predictions3D(
        position=[[x, 0.0, 0.0]],
        quaternion=[[0.0, 0.0, 0.0, 1.0]],
        size=[[2.0, 4.0, 2.0]],
        class_id=labels.encode(["car"]),
        confidence=[0.9],
        instance_id=[1],
        waypoints=np.asarray(waypoints, dtype=np.float64)[None, ...],
        mode_confidence=np.asarray([confidences], dtype=np.float64),
        time_offset=[[100_000_000, 200_000_000, 300_000_000]],  # every 0.1 s
    )


straight = [[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]]

store.log(
    "/ground_truth/objects",
    prediction(0.0, straight, [1.0]),
    at=TimePoint.at(frame=0),
    frame_id="base_link",
)
store.log(
    "/estimation/objects",
    prediction(
        0.05,
        [
            [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],  # right
            [[1.0, 3.0, 0.0], [2.0, 3.0, 0.0], [3.0, 3.0, 0.0]],  # 3 m off
        ],
        [0.6, 0.4],
    ),
    at=TimePoint.at(frame=0),
    frame_id="base_link",
)

matcher = CenterDistanceMatchingSystem.between(
    "/estimation/objects", "/ground_truth/objects", threshold=1.0
)
displacement = MarginalPredictionSystem.on(
    matcher.target,
    "/estimation/objects",
    "/ground_truth/objects",
    top_k=2,
    miss_tolerance=2.0,
    best_of_k=True,
)

Pipeline([matcher, displacement]).run(
    SystemContext(store, FRAME, labels=labels), TimeRange.everything()
)

for target in displacement.targets:
    values = store.range(target, timeline=FRAME, time_range=TimeRange.everything()).materialize(
        MetricValues
    )
    print(target.name, values.value.values)
```

```text
min_ade2 [0. 0.]
min_fde2 [0. 0.]
miss_rate2 [0. 0.]
```

The car's row, then the all-class row over every scored object -- `values.aggregate` reads it.

With `best_of_k=True` the better of the two modes is kept, so ADE and FDE are zero. Drop
`best_of_k` to average over both modes and watch the 3 m one pull the numbers up.

## Known divergences

The miss rate is the fraction of _all_ scored mode/timestep distances over the tolerance, where a
common forecasting definition reports the fraction of _objects_ whose selected trajectory misses at
the final step. See [Metric divergences](metric-divergences.md).

## Where to go next

- [Tracking](tracking.md) -- the same inputs, without futures.
- [Predictions3D](../archetypes/prediction.md) · [Trajectories3D](../archetypes/trajectory.md)
