# Stride definition

How `extract_stride_series_1m_offset.py` cuts strides from the OpenCap marker trajectories (`.trc`) and how
`extract_advanced_kinematics.py` computes stride-level features from the OpenSim joint angles (`.mot`).

## 1. Gait events

For one trial, heel strikes (HS) and toe-off proxies (TO) are detected for each leg (`find_peaks` on the
forward heel position relative to the pelvis):

```
H_R = { h_R[1] < h_R[2] < ... }   right heel strikes
H_L = { h_L[1] < h_L[2] < ... }   left heel strikes
O_R, O_L                          right and left toe-off proxies
```

All heel strikes are merged in time order with a side label: `H = [(t_1, side_1), (t_2, side_2), ...]`.

## 2. Reference side, fixed per trial

```
rho = side_1          the leg of the first heel strike of the trial
rho' = the other leg
```

`rho` is constant within a trial, so the leading leg does not alternate between strides. It only labels which
leg's cycle defines the stride window; it is not used to align participants in time.

## 3. Leading-leg (ipsi) stride

With `H_rho = { h_rho[1] < h_rho[2] < ... < h_rho[n] }`:

```
Stride_ipsi[k] = [ h_rho[k], h_rho[k+1] )      k = 1, ..., n - 1
```

One stride is one complete cycle of the reference leg (heel strike to the next heel strike of the same leg).
Consecutive strides do not overlap. Strides whose duration lies outside the configured bounds
(`gait_event_detection.stride_time_bounds_s`) are discarded.

## 4. Stride index

`Prog[k] = k` for the valid strides of the trial; `Prog = 1` is the first complete cycle of the reference leg.
The analyses use strides with `stride_index <= 2`.

## 5. Opposite-leg (contra) stride

Within `Stride_ipsi[k]` there is exactly one heel strike `c_k` of the opposite leg. The opposite-leg stride is
that leg's own next complete cycle:

```
c_k' = min{ c in H_rho' : c > c_k }
Stride_contra[k] = [ c_k, c_k' )
```

Opposite-leg features are therefore always computed over a complete cycle of that leg, whatever the left-right
asymmetry of cadence. The opposite-leg stride is kept only if its duration is 0.5 to 2 times that of
`Stride_ipsi[k]`; otherwise the row is discarded. At the end of the analysed section the last candidate is
dropped when the closing opposite-leg heel strike lies outside the recording.

## 6. Joint-angle features

The OpenSim model has 30 joint angles: six of the pelvis and trunk (`pelvis_tilt/list/rotation`,
`lumbar_extension/bending/rotation`) and 12 on each side (`hip_flexion/adduction/rotation`, `knee_angle`,
`ankle_angle`, `subtalar_angle`, `mtp_angle`, `arm_flex/add/rot`, `elbow_flex`, `pro_sup`). The `mtp_angle`
channels are not analysed. For a joint angle `x(t)` and a window `W`, for example:

```
mean(k) = (1/|W|) * integral over W of x(t) dt
ROM(k)  = max over W of x(t) - min over W of x(t)
```

The window depends on the angle:

| Angle | Example column | Window `W` | Feature name |
|---|---|---|---|
| bilateral, reference leg | `hip_flexion_r_mean` (rho = R) | `Stride_ipsi[k]` | `hip_flexion_r_ipsi_mean` |
| bilateral, opposite leg | `hip_flexion_l_mean` (rho = R) | `Stride_contra[k]` | `hip_flexion_l_contra_mean` |
| pelvis and trunk | `pelvis_tilt_mean` | `Stride_ipsi[k]` | `pelvis_tilt_{rho}_cycle_mean` |

In each stride only one of the `_ipsi_` and `_contra_` columns of a bilateral feature is present; the analysis
pools them into one feature per physical side (`lib/stride_capped_common.py`).

## 7. Swing time and toe clearance

Each leg's swing time and toe clearance use only that leg's toe-off and heel strike within its own window
(`Stride_ipsi[k]` for the reference leg, `Stride_contra[k]` for the opposite leg).

## 8. Example

```
heel strikes: h1(R, 0.00) h2(L, 0.55) h3(R, 1.10) h4(L, 1.65) h5(R, 2.20) h6(L, 2.75) h7(R, 3.30)
rho = R

Stride_ipsi[1] = [0.00, 1.10)    Stride_contra[1] = [0.55, 1.65)
Stride_ipsi[2] = [1.10, 2.20)    Stride_contra[2] = [1.65, 2.75)
Stride_ipsi[3] = [2.20, 3.30)    Stride_contra[3] needs the next left heel strike; dropped if it is not recorded
```

Opposite-leg strides are shifted by about half a cycle relative to the reference-leg strides. This does not
affect stride-level summaries (mean, range); it matters only for analyses that compare the two legs at the same
instant.
