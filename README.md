# Vibration Trend Classification and Onset Estimation

![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg) ![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Liang-ux911/makefun-vibration-2026/rank.svg) ![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Liang-ux911/makefun-vibration-2026/reward.svg)

Bounty: https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08


Entry for the make.fun bounty
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`.

`main.py` (Python 3.13, standard library only) reads one JSON case per
`.in` file from `MAKEFUN_INPUT_DIR` (default `/input`):

```json
{"timestamps": [0.0, 1.2, ...], "values": [9.1, 8.7, ...]}
```

and writes one JSON line per case to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`):

```json
{"label": "step_stable", "onset_time": 74.09}
```

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. `onset_time` is a number inside the input time range
for the three change labels and `null` otherwise.

## Method

All analysis is in log10-amplitude space (changes are multiplicative).

1. **Low-cluster split** — largest sorted-log gap and 1-D 2-means
   candidates scored by separation over pooled spread; splits that are
   really the two sides of a genuine step/rise are rejected. Sustained
   low runs are inactive floor periods.
2. **Rules A/B** on active readings (floor excluded, glitches counted).
3. **Glitch removal** — isolated points far from a homogeneous
   neighbourhood (operating-level switching is not a glitch).
4. **Level curve** — sliding >=7-day windows; the tracked quantile is
   the median for unimodal series and q75/q90 when recurring operating
   levels would make the median follow the mix proportion.
5. **Model selection** — robust L1 piecewise fits (constant / step /
   rise / spike) with a penalty and a minimum effect size
   (~16% level shift), so negligible drift stays `no_change`.
6. **Step vs rise** — post-onset thirds: a step (even via a ramp) is
   flat across its second half; a rise keeps climbing.
7. **Onset** — exhaustive two-segment least squares on the smoothed
   series near the window split (two constants for jumps, two lines
   for rises with a quadratic-extrapolation root), plus a short
   departure-band walk-back for ramps.
8. **Rule C** — 2-5 elevated tail readings within the 7-day midpoint
   rule, level-aware, with restart-transient and earlier-regime
   exceptions; an earlier confirmed change takes precedence.

Deterministic, no network, no randomness. A 30000-point case runs in
~0.55 s (cap is 1.2 s).

## Local validation

- Public examples (kit checker): 8/8 pass.
- Synthetic suites (known ground truth): ~85% checker-pass on a
  dev-difficulty suite (label accuracy ~93%, median onset error
  ~1.6 days); ~62% checker-pass on a harsher suite stacking noise,
  cycles, operating levels, gaps, glitches and transients at once.
