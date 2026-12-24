# Results, limits and panel questions

Mean ± std over 5 seeds. All settings were locked and committed before the test engines were
scored. Full tables: `final/points.csv` and `final/ranges.csv`.

## 1. Prediction error on NASA's official test engines

RMSE in flights, life capped at 125, one prediction per engine at its last flight.

| Method | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Local only | 13.31 ± 1.18 | 12.51 ± 0.65 | 13.34 ± 0.75 | 12.32 ± 0.33 |
| FedAvg | 13.08 ± 0.40 | 13.64 ± 0.69 | 12.68 ± 1.02 | 12.92 ± 0.15 |
| FedProx | 12.82 ± 0.41 | 13.30 ± 0.34 | 12.64 ± 1.12 | 13.14 ± 0.24 |
| Pooled (not allowed in practice) | 12.82 ± 0.77 | 12.98 ± 0.60 | 12.08 ± 1.14 | 12.15 ± 0.67 |
| FedAvg, 5 models averaged | 12.52 ± 0.12 | 12.97 ± 0.35 | 11.97 ± 0.46 | 12.17 ± 0.15 |

Against raw, uncapped life, FedAvg scores 14.03 / 24.34 / 13.98 / 25.07. FD002 and FD004 have
test engines with up to 195 flights left, and a capped model never says more than 125. Always
say which version you are quoting.

NASA score (lower is better):

| Method | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Local only | 286 ± 60 | 968 ± 232 | 836 ± 185 | 866 ± 78 |
| FedAvg | 323 ± 38 | 1295 ± 243 | 702 ± 375 | 883 ± 87 |
| FedProx | 300 ± 48 | 1180 ± 86 | 609 ± 311 | 879 ± 100 |
| Pooled | 271 ± 54 | 983 ± 117 | 489 ± 396 | 795 ± 139 |
| FedAvg, 5 models averaged | 296 ± 22 | 1079 ± 72 | 411 ± 127 | 724 ± 45 |

## 2. Ranges on the official test engines (goal: right 90% of the time)

| Method | FD001 | FD002 | FD003 | FD004 | Mean width | Near failure: right / width |
|---|---|---|---|---|---|---|
| Deep ensemble | 87.6% | 87.2% | 92.0% | 87.7% | 31.0 | 99.2% / 30.0 |
| Quantile regression | 85.4% | 85.6% | 89.6% | 84.4% | 27.4 | 94.3% / 17.2 |
| Plain conformal | 86.2% | 86.5% | 89.8% | 86.3% | 32.8 | 99.8% / 34.1 |
| **Ours** | **92.0%** | **90.4%** | **95.4%** | **90.9%** | 33.7 | 95.3% / **15.3** |

Near failure means 30 or fewer true flights left. Our "at least N flights" limit held 91.6% of the time.

## 3. Targets

| Target | Result |
|---|---|
| Pooled FD001 RMSE around 15 or better | **Met**: 12.82 |
| Federated close to pooled | **Met**: within 0.8 flights for every operator |
| Federated clearly better than local-only | **Not met**, see below |
| Our coverage 88-92% for every operator | **Three of four**. FD003 is 95.4%: safe, but wider than needed |

## 4. What worked

- **One range method that is safe for all four operators.** On the official test it is the only
  one of the four at or above 90% everywhere.
- **Useful ranges near failure.** Half as wide as plain conformal (15 against 34 flights), and
  still right 95% of the time. The RUL bands do this: without them the validation width near
  failure was 39.5 flights instead of 15.2.
- **Looking back 80 flights and knowing engine age** gave most of the accuracy gain.

## 5. What did not work, and why

- **Federated does not clearly beat local-only.** On the official test it is slightly better for
  the two small operators (FD001, FD003) and slightly worse for the two large ones (FD002, FD004).
  FD002 and FD004 have about 150 training engines each, enough to learn alone, and a shared model
  is a compromise between operators. On every flight of the test engines, not just the last one,
  FedAvg does win (mean RMSE 11.02 against 12.05, better in 18 of 20 operator-seed pairs). So
  the gain is in steadier predictions over an engine's life, not in the headline number.
- **FedProx and FedAvg are the same** within noise. One local epoch per round leaves little drift
  for FedProx to correct.
- **Our ranges are wide for healthy engines**: 40 flights against 31 for plain at 61+ flights left.
- **Plain conformal wins on one view.** Counting every flight of the test engines, plain is right
  89-93% of the time per operator at 27 flights wide. Ours is right 94-97% at 33 wide, so it is
  overcautious there. Two reasons: most of those flights are healthy ones, which dominate plain's
  single setting and so suit it; and with only 20 calibration engines (FD001, FD003) our method
  must add a safety margin of one engine in 21.
- **Flying condition adds almost nothing** as a calibration group once sensors are scaled per
  condition. It stays in because the design asked for it and it does no harm.
- **In the demo, plain warns slightly more reliably** (seed 0: 96% of FD004 engines against our
  92%). Its range near failure is so wide that the warning is nearly always on by then.

## 6. Limits

- C-MAPSS is simulated. Four subsets play four airlines; real ones would differ more.
- The clients run on one computer. Raw rows never pass between them in the code, but weights can
  still leak information. There is no encryption or differential privacy.
- FD001 and FD003 have 100 test engines, so one coverage figure can move about 3 points by luck.
- The 90% promise is for a new engine, on average, within a predicted band. Nobody can promise it
  for each TRUE life band, because true life is unknown in flight. We measure that instead.
- The promise assumes new engines resemble the calibration engines. Test engines stop at an
  arbitrary point in life, so this holds only roughly.

## 7. Likely panel questions

1. **Why not pool the data?** Airlines treat engine data as commercially sensitive. Pooled is our
   reference only, and FedAvg comes within 0.8 flights of it without moving a row.
2. **If local-only is as good, why federate?** The small operators gain a little, everyone's
   predictions are steadier across the engine's life, and there is one model to maintain. For a
   large operator, accuracy alone is not a reason to join. We report that openly.
3. **What exactly is shared?** Weights, window counts and validation RMSE, plus error histogram
   counts for the plain conformal baseline only. Our own calibration shares nothing.
4. **What is conformal prediction?** Measure how wrong the model was on engines it never trained
   on, then widen new predictions by the error that covered 90% of those.
5. **What is new in yours?** One correction for everybody is too narrow for some and too wide for
   others. We compute it per operator, flying condition and predicted-life band, inside each
   operator, and count engines instead of windows.
6. **Why does counting engines matter?** Neighbouring windows of one engine are almost the same.
   Twenty engines give about 20 independent facts, not 5000. Treating windows as independent
   claims more certainty than the data holds.
7. **Why band on predicted life?** In flight the true life is unknown, so a rule using it could
   not be applied.
8. **Why cap life at 125?** Early sensor readings show no wear, so 150 and 200 flights left look
   identical. We say "125 or more" and also report uncapped error.
9. **How do you know there is no leakage?** Splits are by engine, scaling uses training engines
   only, and stage 1 recomputes both and stops if they disagree. Settings were committed to git
   before the test was scored.
10. **Why is FD003 at 95%, not 90%?** Only 20 calibration engines, so the method errs on the safe
    side. More engines would tighten it.
11. **Is this better than your minor project?** The saved notebook shows 15.65 RMSE on FD001.
    Uncapped, as there, pooled now gives 13.91 and FedAvg 14.03, with stricter data splits.
12. **What next?** Let each operator fine-tune the shared model on its own engines, tighten the
    ranges for healthy engines, and add secure aggregation.
