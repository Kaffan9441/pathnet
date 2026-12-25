test: 18 drives, 11133 examples (10998 moving). Average error in metres; lower is better.

**100% of the moving examples are on road outside this split's training set.** Baselines with "known_speed" and ego_motion_mlp are given the measured speed; the video model is not. Path to quote, chosen on validation: m1b-motion-all: most confident.

| all moving (n=10998) | score | ade | along | sideways | at_1s | at_2s | at_3s |
|---|---|---|---|---|---|---|---|
| m1b-motion-all: most confident | 0.50 | 1.11 | 1.02 | 0.24 | 0.63 | 1.41 | 2.41 |
| m1b-motion-all: safest | 0.50 | 1.09 | 1.01 | 0.24 | 0.62 | 1.39 | 2.37 |
| m1b-motion-all: best of K (needs the answer) | 0.29 | 0.49 | 0.36 | 0.24 | 0.28 | 0.60 | 1.17 |
| straight_known_speed | 0.64 | 1.31 | 0.35 | 1.14 | 0.62 | 1.65 | 3.23 |
| straight_typical_speed | 3.23 | 15.60 | 15.55 | 0.67 | 10.04 | 20.12 | 30.27 |
| turn_known_speed | 0.53 | 1.02 | 0.34 | 0.83 | 0.55 | 1.29 | 2.32 |
| ego_motion_mlp | 0.32 | 0.62 | 0.19 | 0.54 | 0.31 | 0.77 | 1.53 |

| speed: stopped (<7 km/h) (n=135) | score | ade | along | sideways | at_1s | at_2s | at_3s |
|---|---|---|---|---|---|---|---|
| m1b-motion-all: most confident | 0.44 | 1.88 | 1.88 | 0.10 | 1.05 | 2.43 | 4.05 |
| m1b-motion-all: safest | 0.41 | 1.55 | 1.54 | 0.11 | 0.99 | 2.01 | 3.05 |
| m1b-motion-all: best of K (needs the answer) | 0.23 | 0.65 | 0.65 | 0.08 | 0.45 | 0.73 | 1.49 |
| straight_known_speed | 0.15 | 0.62 | 0.62 | 0.04 | 0.21 | 0.78 | 1.77 |
| straight_typical_speed | 4.21 | 28.60 | 28.59 | 0.62 | 18.58 | 36.95 | 54.91 |
| turn_known_speed | 0.12 | 0.62 | 0.62 | 0.03 | 0.21 | 0.78 | 1.77 |
| ego_motion_mlp | 0.11 | 0.42 | 0.41 | 0.03 | 0.12 | 0.50 | 1.32 |

| speed: slow (7-50) (n=1285) | score | ade | along | sideways | at_1s | at_2s | at_3s |
|---|---|---|---|---|---|---|---|
| m1b-motion-all: most confident | 0.29 | 1.08 | 1.07 | 0.08 | 0.51 | 1.38 | 2.60 |
| m1b-motion-all: safest | 0.27 | 0.95 | 0.94 | 0.08 | 0.46 | 1.21 | 2.26 |
| m1b-motion-all: best of K (needs the answer) | 0.17 | 0.39 | 0.36 | 0.07 | 0.24 | 0.45 | 0.92 |
| straight_known_speed | 0.29 | 0.73 | 0.69 | 0.12 | 0.27 | 0.94 | 1.97 |
| straight_typical_speed | 2.96 | 19.88 | 19.87 | 0.44 | 12.83 | 25.66 | 38.48 |
| turn_known_speed | 0.22 | 0.70 | 0.69 | 0.07 | 0.26 | 0.90 | 1.89 |
| ego_motion_mlp | 0.30 | 0.52 | 0.39 | 0.23 | 0.22 | 0.64 | 1.34 |

| speed: medium (50-90) (n=1076) | score | ade | along | sideways | at_1s | at_2s | at_3s |
|---|---|---|---|---|---|---|---|
| m1b-motion-all: most confident | 0.84 | 1.75 | 1.60 | 0.44 | 0.99 | 2.24 | 3.80 |
| m1b-motion-all: safest | 0.84 | 1.74 | 1.59 | 0.44 | 0.99 | 2.22 | 3.77 |
| m1b-motion-all: best of K (needs the answer) | 0.49 | 0.82 | 0.59 | 0.41 | 0.46 | 0.99 | 1.90 |
| straight_known_speed | 0.77 | 1.44 | 0.49 | 1.20 | 0.60 | 1.83 | 3.70 |
| straight_typical_speed | 2.26 | 5.48 | 5.22 | 0.98 | 3.38 | 7.04 | 11.11 |
| turn_known_speed | 0.55 | 0.93 | 0.46 | 0.67 | 0.46 | 1.16 | 2.28 |
| ego_motion_mlp | 0.37 | 0.62 | 0.28 | 0.48 | 0.26 | 0.75 | 1.67 |

| speed: fast (>90 km/h) (n=8637) | score | ade | along | sideways | at_1s | at_2s | at_3s |
|---|---|---|---|---|---|---|---|
| m1b-motion-all: most confident | 0.48 | 1.03 | 0.94 | 0.24 | 0.60 | 1.31 | 2.20 |
| m1b-motion-all: safest | 0.48 | 1.03 | 0.94 | 0.24 | 0.60 | 1.31 | 2.21 |
| m1b-motion-all: best of K (needs the answer) | 0.28 | 0.47 | 0.33 | 0.24 | 0.26 | 0.57 | 1.11 |
| straight_known_speed | 0.61 | 1.38 | 0.29 | 1.28 | 0.67 | 1.73 | 3.36 |
| straight_typical_speed | 3.28 | 16.22 | 16.20 | 0.67 | 10.45 | 20.93 | 31.44 |
| turn_known_speed | 0.52 | 1.08 | 0.27 | 0.97 | 0.60 | 1.37 | 2.38 |
| ego_motion_mlp | 0.29 | 0.64 | 0.14 | 0.59 | 0.33 | 0.79 | 1.54 |

| curve: straight (radius >2 km) (n=5337) | score | ade | along | sideways | at_1s | at_2s | at_3s |
|---|---|---|---|---|---|---|---|
| m1b-motion-all: most confident | 0.41 | 1.08 | 1.03 | 0.17 | 0.62 | 1.38 | 2.29 |
| m1b-motion-all: safest | 0.41 | 1.07 | 1.03 | 0.17 | 0.62 | 1.37 | 2.29 |
| m1b-motion-all: best of K (needs the answer) | 0.25 | 0.45 | 0.36 | 0.17 | 0.27 | 0.55 | 0.98 |
| straight_known_speed | 0.53 | 1.00 | 0.35 | 0.80 | 0.56 | 1.28 | 2.17 |
| straight_typical_speed | 2.86 | 15.20 | 15.17 | 0.54 | 9.81 | 19.61 | 29.41 |
| turn_known_speed | 0.54 | 1.01 | 0.35 | 0.82 | 0.55 | 1.29 | 2.29 |
| ego_motion_mlp | 0.31 | 0.61 | 0.18 | 0.52 | 0.31 | 0.76 | 1.45 |

| curve: gentle (500 m-2 km) (n=5209) | score | ade | along | sideways | at_1s | at_2s | at_3s |
|---|---|---|---|---|---|---|---|
| m1b-motion-all: most confident | 0.48 | 0.98 | 0.90 | 0.26 | 0.55 | 1.25 | 2.17 |
| m1b-motion-all: safest | 0.47 | 0.96 | 0.88 | 0.26 | 0.55 | 1.23 | 2.12 |
| m1b-motion-all: best of K (needs the answer) | 0.28 | 0.46 | 0.30 | 0.26 | 0.24 | 0.54 | 1.14 |
| straight_known_speed | 0.69 | 1.52 | 0.34 | 1.40 | 0.65 | 1.88 | 3.99 |
| straight_typical_speed | 3.34 | 16.03 | 16.00 | 0.70 | 10.31 | 20.68 | 31.13 |
| turn_known_speed | 0.52 | 1.01 | 0.32 | 0.86 | 0.55 | 1.29 | 2.29 |
| ego_motion_mlp | 0.30 | 0.62 | 0.17 | 0.55 | 0.31 | 0.77 | 1.51 |

| curve: sharp (<500 m) (n=452) | score | ade | along | sideways | at_1s | at_2s | at_3s |
|---|---|---|---|---|---|---|---|
| m1b-motion-all: most confident | 1.57 | 2.85 | 2.41 | 1.02 | 1.51 | 3.62 | 6.50 |
| m1b-motion-all: safest | 1.53 | 2.72 | 2.28 | 1.03 | 1.48 | 3.44 | 6.11 |
| m1b-motion-all: best of K (needs the answer) | 0.91 | 1.49 | 0.89 | 0.93 | 0.73 | 1.81 | 3.70 |
| straight_known_speed | 1.19 | 2.53 | 0.64 | 2.22 | 0.86 | 3.21 | 7.03 |
| straight_typical_speed | 5.30 | 15.38 | 14.95 | 1.88 | 9.65 | 19.77 | 30.64 |
| turn_known_speed | 0.63 | 1.11 | 0.52 | 0.77 | 0.46 | 1.39 | 2.95 |
| ego_motion_mlp | 0.49 | 0.86 | 0.39 | 0.63 | 0.23 | 1.03 | 2.69 |

| road: new (n=10998) | score | ade | along | sideways | at_1s | at_2s | at_3s |
|---|---|---|---|---|---|---|---|
| m1b-motion-all: most confident | 0.50 | 1.11 | 1.02 | 0.24 | 0.63 | 1.41 | 2.41 |
| m1b-motion-all: safest | 0.50 | 1.09 | 1.01 | 0.24 | 0.62 | 1.39 | 2.37 |
| m1b-motion-all: best of K (needs the answer) | 0.29 | 0.49 | 0.36 | 0.24 | 0.28 | 0.60 | 1.17 |
| straight_known_speed | 0.64 | 1.31 | 0.35 | 1.14 | 0.62 | 1.65 | 3.23 |
| straight_typical_speed | 3.23 | 15.60 | 15.55 | 0.67 | 10.04 | 20.12 | 30.27 |
| turn_known_speed | 0.53 | 1.02 | 0.34 | 0.83 | 0.55 | 1.29 | 2.32 |
| ego_motion_mlp | 0.32 | 0.62 | 0.19 | 0.54 | 0.31 | 0.77 | 1.53 |

| points ahead | method | total | forward | sideways |
|---|---|---|---|---|
| 10-20 m | m1b-motion-all: most confident | 0.526 | 0.513 | 0.058 |
| 30-50 m | m1b-motion-all: most confident | 1.045 | 0.992 | 0.191 |
| 10-20 m | m1b-motion-all: safest | 0.513 | 0.499 | 0.058 |
| 30-50 m | m1b-motion-all: safest | 1.041 | 0.987 | 0.191 |
| 10-20 m | m1b-motion-all: best of K (needs the answer) | 0.225 | 0.202 | 0.058 |
| 30-50 m | m1b-motion-all: best of K (needs the answer) | 0.447 | 0.347 | 0.192 |
| 10-20 m | straight_known_speed | 0.460 | 0.240 | 0.262 |
| 30-50 m | straight_known_speed | 1.093 | 0.284 | 0.963 |
| 10-20 m | straight_typical_speed | 8.538 | 8.518 | 0.328 |
| 30-50 m | straight_typical_speed | 12.788 | 12.675 | 1.053 |
| 10-20 m | turn_known_speed | 0.437 | 0.240 | 0.234 |
| 30-50 m | turn_known_speed | 0.894 | 0.281 | 0.745 |
| 10-20 m | ego_motion_mlp | 0.284 | 0.135 | 0.191 |
| 30-50 m | ego_motion_mlp | 0.527 | 0.150 | 0.464 |
