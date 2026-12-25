# Experiments after v1

Written on 25 December 2026, before any model had been trained on the geographic split. What was already known: v1's scores on the original validation drives, including a small slice (913 frames) of road that training had not seen.

## The problem

v1 steers well on road it trained on and badly on road it didn't. It also gets speed wrong everywhere. All 63 drives in chunks 1-3 follow one corridor about 20 km long, so a network can do well by recognising the place.

## How runs are judged

**Primary metric: new-road score = √(error along the road × error sideways)**

- measured on the validation side of `splits/geographic.json`: whole drives, on a 2 km stretch that no training drive comes within 300 m of
- both errors are averages over the 3 s path, in metres, on moving frames, for the path the model is most confident in
- lower is better
- **the number that decides is the one `scripts/evaluate.py --split splits/geographic.json` reports.** It scores every 4th frame. The training log scores every 10th, and is only used to pick the best epoch within a run

Why not plain average error: speed mistakes are about 20 times bigger than steering mistakes here, so steering would hardly count. In this score, halving either error helps equally. Both parts are always reported next to it.

**A run wins** if its score is more than 5% lower than the run it is compared with. Anything closer counts as a tie, and the simpler setup is kept. This stretch gives about 12 minutes from 6 drives, so small differences can be luck. The winner is repeated with another `--seed` to see how big luck is.

**Also reported, never used to choose:** sideways error on sharp curves of the new road, average error, and the same scores on the original validation drives.

**The test side is not looked at** until one final model is chosen. Then it is scored once, with the path-picking rule (most confident or safest) that validation chose for that model.

## Changes made after the first run had started

Written down on 25 December 2026 at about 4 AM. The only new result known by then was the training log of `m1-motion-geo`, which looked promising.

- **The first `m1-motion-geo` run chose its best epoch by average error, not by the score above.** Its weights can't be compared fairly with the later runs. It is repeated from the current code as `m1b-motion-geo`, and only the repeat counts.
- **The set of examples became slightly smaller.** Every model now needs 18 dropped-frame-free frames of past instead of 16, whether it uses the extra two or not, so that all runs are scored on the same examples. That removes 1,310 of 649,281 examples (0.2%) in chunks 1-3. Scores from before this change, v1's included, have to be measured again before they are compared.
- **All weights are kept**, one file per epoch, so that the choice of epoch can be checked later.
- **When more chunks are added,** the held-out stretches and every held-out drive stay where they are. New held-out drives come only from the new chunks.

- **Run 4 was planned with run 3's settings.** Run 3 lost to run 2, so run 4 uses run 2's settings. This was decided after seeing runs 1 to 3 and before starting run 4.

## Why frame pairs

`scripts/probe_motion.py` trains two small networks to read speed from video. They differ only in what the image part sees. The same clip is played at 0.5, 1 and 1.5 times the speed. One training clip as an example:

| True speed (m/s) | Each frame alone (v1's design) | Frame pairs |
| --- | --- | --- |
| 14.4 | 30.0 | 14.9 |
| 29.1 | 29.9 | 28.6 |
| 43.5 | 30.0 | 44.2 |

The first network had learned what the place looks like, not how fast the car was going. Both failed on two unseen drives (mean errors 11.0 and 11.2 m/s), but they had only five minutes of video to learn from. So this shows that pairs make motion usable. It does not show that they work on new roads.

## Runs

| # | Run | Changes | Question |
| --- | --- | --- | --- |
| 1 | `v2-newroads` | v1's settings, geographic split | How bad is v1's design on new road? The control. |
| 2 | `m1b-motion-geo` | frame pairs, speed estimate, playback speed | Does seeing motion fix speed on new road? |
| 3 | `r1-robust-geo` | run 2 + strong augmentation, flips, averaged weights, dropout | Does spoiling the "I know this place" clues fix steering on new road? |
| 4 | `m1b-motion-all` | run 2 on all ten chunks, scored on the same `splits/geographic.json` validation side | Do more days on the same road help on a new one? |
| 5 | winner, `--seed 1` | nothing else | How much of the difference was luck? |
| 6 | winner, `--backbone regnet_y_400mf` | another pretrained network | Is the backbone the limit? |
| 7 | winner, 40 epochs | longer training | Is it still learning at 20? Only if run 3 or 4 was still improving at the end. |

## Results on the validation stretch

Road that no training drive comes within 300 m of: 6 drives, 3,099 moving examples, most confident path, metres. Lower is better.

| Run | New-road score | Average error | Along the road | Sideways |
| --- | ---: | ---: | ---: | ---: |
| 1. `v2-newroads` (control) | 1.41 | 4.56 | 4.43 | 0.45 |
| 2. `m1b-motion-geo` | **0.91** | **2.19** | **2.06** | **0.40** |
| 3. `r1-robust-geo` | 1.07 | 2.75 | 2.60 | 0.44 |
| 4. `m1b-motion-all` | 0.91 | 2.42 | 2.32 | 0.36 |
| *Camera-free network, told the car's speed* | 0.37 | 0.61 | 0.38 | 0.36 |
| *Keep turning, told the car's speed* | 0.49 | 0.84 | 0.64 | 0.38 |

- **Run 2 wins.** Its score is 35% lower than the control's, and nearly all of that is speed: the error along the road fell from 4.43 to 2.06 m. Steering improved only a little.
- **Run 3 did not help.** Strong augmentation, flips, averaged weights and dropout together made the score 18% worse than run 2. They were added in one step, so this doesn't say which of them hurt.
- **The baselines that are told the car's speed are still clearly better.** The video models have to work speed out from pixels.
- **Where the camera helps, and where it doesn't.** Above 90 km/h, run 2 is 0.25 m off sideways and the camera-free network 0.32 m. On sharp curves it is the other way round: 0.97 m against 0.62 m.
- **Run 4 ties with run 2 here.** 3.3 times more training video, all from the same road, made steering better (0.36 m against 0.40) and speed worse (2.32 m against 2.06). The two cancel out in the score.

## Choosing the final model

Written on 25 December 2026, before anything was scored on the test side.

The rule at the top gives a tie between runs 2 and 4. They have the same settings and differ only in training data, so "keep the simpler setup" doesn't decide it. **I broke the tie after seeing the validation numbers below, which the rule did not plan for.** `splits/geographic-all.json` has more validation drives on the same held-out road: 20 instead of 6, 8,359 moving examples.

| Run | New-road score | Average error | Along the road | Sideways |
| --- | ---: | ---: | ---: | ---: |
| 1. `v2-newroads` (control) | 1.25 | 3.52 | 3.40 | 0.46 |
| 2. `m1b-motion-geo` | 0.76 | 1.50 | 1.33 | 0.44 |
| 4. `m1b-motion-all` | **0.58** | **1.41** | **1.33** | **0.26** |
| *Camera-free network, told the car's speed* | 0.36 | 0.68 | 0.22 | 0.57 |
| *Keep turning, told the car's speed* | 0.57 | 1.01 | 0.42 | 0.78 |

- **The final model is run 4, `m1b-motion-all`.** Its score is 24% lower than run 2's, and nearly all of that is steering.
- **This comparison leans a little towards run 4,** because its best epoch was chosen on these same drives. Its last six epochs score between 0.58 and 0.64 in the training log, so the choice of epoch can't explain a gap this big.
- **The test side is still untouched,** so its score is fair however the choice was made here. It is scored once, on `splits/geographic-all.json` (21 drives, 37 minutes), with the most confident path, as validation chose.

## Final test, scored once

`m1b-motion-all`, most confident path, on road and drives that no training or choice ever used: 10,998 moving examples from 18 drives (3 of the 21 have nothing to score there). The full report is in [results/](../results/test_geographic-all.md).

| | New-road score | Average error | Along the road | Sideways |
| --- | ---: | ---: | ---: | ---: |
| **pathnet** (video only) | **0.50** | **1.11** | **1.02** | **0.24** |
| Camera-free network, told the car's speed | 0.32 | 0.62 | 0.19 | 0.54 |
| Keep turning, told the car's speed | 0.53 | 1.02 | 0.34 | 0.83 |
| Straight, told the car's speed | 0.64 | 1.31 | 0.35 | 1.14 |
| Straight, at the average speed | 3.23 | 15.60 | 15.55 | 0.67 |

- **Steering is where the camera wins:** less than half the camera-free network's sideways error.
- **Speed is where it loses:** 1.02 m along the road against 0.19 m for the network that is told the speed.
- **Sharp curves are its weak spot** (under 500 m radius, 452 examples): 1.02 m sideways against 0.63 m.
- **The test score is better than the validation score (0.50 against 0.58).** 79% of the test examples are above 90 km/h, which is what the model does best.

## How much is luck?

Run 5 is the final model trained again with `--seed 1` and nothing else changed. It was scored on validation only, after the final test, and it changes neither the final model nor its test score.

| Validation set | Final model | Same settings, other seed | Difference in score |
| --- | ---: | ---: | ---: |
| 20 drives (8,359 examples) | 0.58 (sideways 0.26) | 0.60 (sideways 0.28) | 3% |
| 6 drives (3,099 examples) | 0.91 (sideways 0.36) | 0.97 (sideways 0.42) | 7% |

- **The 5% rule was too tight for the 6-drive stretch.** Luck alone moved the score by 7% there, so a small win on it means nothing.
- **The two big differences are safe.** Frame pairs with speed training were 35% better than the control, and more data was 24% better on the 20 drives.
- **Sharp curves vary most:** 0.85 m sideways with one seed and 1.12 m with the other, on the 6 drives' 570 sharp-curve examples.
- This is one repeat, so it shows roughly how big luck is and no more.
