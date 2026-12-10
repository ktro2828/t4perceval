# Metric divergences

Where the metric implementations differ from the standard or official benchmark definitions, and
from `autoware_perception_evaluation`.

This page is the authority the [benchmark](https://github.com/ktro2828/t4perceval/blob/main/benchmarks/README.md) checks against: `compare.py --check`
classifies every numerical difference from `perception_eval` against the numbered items below and
fails on any that is not here. An unexplained divergence is a regression; an explained one is a
design decision.

## Important findings

### 1. Prediction metrics ignore validity masks and time offsets (resolved)

**Resolved.** `MarginalPredictionSystem` now requires `TIME_OFFSET` on both sides and honours
`MODE_VALID` / `TIMESTEP_VALID`: each valid ground-truth step is scored against the prediction
interpolated at the same time offset (the current position anchors offset 0, and a prediction that
ends early is held at its last valid point); invalid modes never enter the top-k or the best-of-k choice;
invalid ground-truth steps are not scored and FDE is taken at the last valid one; ADE and FDE are
averaged per object first. See
[Prediction evaluation](prediction.md#how-the-metric-reads-them). On dense trajectories that share one time axis the numbers are unchanged. The number is kept so that
the references to later items stay stable.

As originally found, the metric did not require or use `MODE_VALID`, `TIMESTEP_VALID`, or
`TIME_OFFSET`, so padded modes and timesteps contributed to ADE, FDE and miss rate, an invalid mode
could be selected among the top-k, and trajectories with different temporal intervals were compared
by array index alone.

### 2. APH differs from the Waymo definition

[`t4perceval/system/metric/detection.py`](https://github.com/ktro2828/t4perceval/blob/main/t4perceval/system/metric/detection.py) treats heading similarity as a fractional true-positive count and uses that value for both recall and precision.

In the Waymo APH definition:

- Recall is calculated from the ordinary true-positive count.
- Heading-aware precision uses the sum of heading similarities divided by the number of true positives and false positives.

The current implementation therefore also changes the denominator and treats a true positive with zero heading similarity as a false positive.

This behavior is compatible with the corresponding implementation in `autoware_perception_evaluation`, but it is not compatible with the [official Waymo implementation](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/metrics/detection_metrics.cc).

### 3. AP matching is not performed in confidence order (resolved for AP)

**Resolved for AP.** Matchers take `assignment="greedy"`, which walks the estimations in descending confidence and gives each the best-scoring ground truth still available, as the [official nuScenes implementation](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/algo.py) does. `average_precision_sweep` uses it by default, so AP, APH and their means follow nuScenes; on the dense benchmark scene AP and mAP now agree with `perception_eval` exactly. The number is kept so that the references to later items stay stable.

As originally found, every matcher fixed all associations with a globally optimal Hungarian assignment in [`t4perceval/system/matching/base.py`](https://github.com/ktro2828/t4perceval/blob/main/t4perceval/system/matching/base.py), and AP then ranked the resulting verdicts by confidence in [`t4perceval/system/metric/detection.py`](https://github.com/ktro2828/t4perceval/blob/main/t4perceval/system/metric/detection.py). With one ground truth and two predictions inside the threshold -- a high-confidence one slightly farther away and a low-confidence one very close -- Hungarian made the low-confidence prediction the true positive, whereas nuScenes makes the high-confidence one the true positive, and the AP values differed.

**Still differs elsewhere:** matchers default to `assignment="hungarian"`, which is conventional for CLEAR and is what the tracking and prediction metrics use, while `perception_eval` matches greedily in confidence order everywhere (and pairs leftovers across labels in a second pass). The benchmark classifies the resulting prediction differences under this item (`hungarian-vs-greedy`). A matcher built by hand for AP needs `assignment="greedy"` to follow nuScenes.

## CLEAR tracking findings

### 4. An identity change across a missing frame is counted as an ID switch

[`ClearSystem._count_switches()`](https://github.com/ktro2828/t4perceval/blob/main/t4perceval/system/metric/tracking.py) only receives rows that were counted as true positives. Frames where the object was missed disappear before switch counting.

For example:

```text
time:        0  1  2
GT 100:      1  -  2
```

Calling `_count_switches()` with times `[0, 2]`, ground-truth IDs `[100, 100]`, and estimation IDs `[1, 2]` returns `1`.

This conflicts with the method documentation, which says that only the immediately preceding frame is compared.

### 5. MOTA is clamped to zero (clamp resolved)

**The clamp is resolved.** [`t4perceval/system/metric/tracking.py`](https://github.com/ktro2828/t4perceval/blob/main/t4perceval/system/metric/tracking.py) now reports standard CLEAR MOTA, `(TP - FP - IDSW) / GT`, which goes negative once the errors outnumber the ground-truth objects. It used to apply `max(0.0, ...)`, which made every such tracker read 0. `perception_eval` still clamps, so where a class's MOTA is negative the two libraries differ; the benchmark classifies that difference under this item (`mota-clamped`). The number is kept so that references to later items stay stable.

**Still open:** when class-agnostic matching is enabled, a matched pair with different ground-truth and estimation classes is not counted as a true positive, but the estimation is not counted as a false positive for its predicted class either.

## Divergences from `autoware_perception_evaluation` found by the benchmark

`benchmarks/compare.py` feeds both libraries the same synthetic scene and compares every
metric value (see `benchmarks/results/latest.md`). In a scene where every estimate has exactly
one feasible ground truth the two agree to within floating-point noise; a dense scene exposes
items 3 (in prediction), 4 and 5 above and the three below. None of these is a bug in
`t4perceval`; they are recorded so the benchmark can classify a difference as known rather than
unexplained.

### 6. MOTP uses the previous frame's distance for a continuing pair

`perception_eval`'s `CLEAR` adds the _previous_ frame's matching score when a pair persists
from one frame to the next (`clear.py`, `tp_matching_score += prev_obj_result...`), whereas
[`t4perceval/system/metric/tracking.py`](https://github.com/ktro2828/t4perceval/blob/main/t4perceval/system/metric/tracking.py) averages
the current frame's scores. The two agree only when an object's offset is constant over time.

### 7. APH in `perception_eval` loses the heading sign

`perception_eval` reads a heading through `pyquaternion.Quaternion.radians`, which is the
rotation _angle_ and therefore `|yaw|` for a rotation about z. `t4perceval` uses the signed yaw.
A heading error across zero is counted differently, so APH agrees only while every yaw stays
within one half-turn of the same sign.

### 8. `perception_eval` also counts an ID switch on the estimation side

`perception_eval`'s `_is_id_switched` reports a switch when one estimation id moves to a
different ground truth, in addition to the ground truth changing estimation ids.
`t4perceval` counts only the latter, so `id_switch` (and through it MOTA) can be lower.

## Definition differences

### Classification accuracy

The accuracy reported by [`t4perceval/system/metric/classification.py`](https://github.com/ktro2828/t4perceval/blob/main/t4perceval/system/metric/classification.py) is:

```text
TP / (TP + FP + FN)
```

This is Jaccard/IoU rather than conventional classification accuracy. It can be reasonable when true negatives cannot be defined, but the name `accuracy` may be misleading.

### Segmentation mIoU

`t4perceval/system/metric/segmentation.py` reports a class whose union is empty -- never in the ground truth and never predicted -- as `NaN`, and averages the mIoU over the defined classes only.

Benchmarks differ here. Some Cityscapes-derived scripts score an absent class as `1.0` or `0.0` before averaging; mmsegmentation averages with `nanmean` over classes present in the ground truth, which additionally drops a class that was only ever _predicted_ (here that class is defined, with IoU `0.0`). An ignored class (`ignore=`, and `UNKNOWN_CLASS_ID` by default) leaves the class axis entirely, so a prediction of it is a false negative for the true class rather than a false positive for the ignored one -- the "void" convention -- and pixel accuracy excludes ignored elements from its denominator.

### FP validation threshold

`FpValidationSystem` scores a false-positive annotation at the matching threshold of the
ground-truth class, `false_positive`, because every matcher resolves per-class thresholds by the
ground-truth class. `perception_eval` looks the threshold up by the **estimation's** label instead,
since the annotation's own label says nothing about the object's size. The task therefore runs at
one threshold here. `perception_fp_validation_lsim.py` configures the same value for every label,
so its numbers are unaffected; a per-label `matching_threshold_list` is not reproducible.

### Joint prediction: choosing the world, and the thresholds

`JointPredictionSystem` matches the Argoverse 2 API's per-world quantities
(`compute_world_ade`, `compute_world_fde`, `compute_world_misses`, `compute_world_collisions`), but
the API does not say how the challenge picks one world per scenario, and that rule could not be
confirmed from a written definition. Here minADE and minFDE each pick their own world, and the miss
and collision rates are read on the minFDE world. The Waymo interaction challenge instead counts a
scene as a hit when _any_ of its top-k joint modes keeps every agent within tolerance.

A miss is a final displacement `>= miss_tolerance`, as in `MarginalPredictionSystem`; the Argoverse 2
API uses a strict `>`. The two differ only at exactly the tolerance. Collisions use a strict `<`, as
the API does.

### Prediction miss rate

The current prediction miss rate is the fraction of all mode/timestep distances that exceed the tolerance.

A common forecasting definition instead reports the fraction of objects whose selected or best trajectory has a final displacement above the threshold. For an example, see the [official Argoverse implementation](https://github.com/argoverse/argoverse-api/blob/master/argoverse/evaluation/eval_forecasting.py).
