# Corrected-manifest five-seed U-Net, UE and SR results

All thresholds were selected on validation data before formal test access. No test-time threshold adjustment or retraining was performed.

## Validation

| Metric | U-Net mean ± SD | UE mean ± SD | SR mean ± SD | SR−UE mean [95% CI] | SR−UE direction |
|---|---:|---:|---:|---:|---:|
| average_precision | 0.511762 ± 0.013159 | 0.542186 ± 0.006876 | 0.541527 ± 0.011732 | -0.000658 [-0.020820, +0.019503] | 2/5 positive |
| dice | 0.546940 ± 0.011492 | 0.556954 ± 0.007249 | 0.558074 ± 0.008144 | +0.001120 [-0.011576, +0.013816] | 2/5 positive |
| precision | 0.514609 ± 0.014579 | 0.526371 ± 0.012173 | 0.493245 ± 0.016103 | -0.033126 [-0.051547, -0.014705] | 0/5 positive |
| recall | 0.585008 ± 0.031229 | 0.592244 ± 0.025146 | 0.645422 ± 0.042634 | +0.053177 [+0.001818, +0.104537] | 4/5 positive |
| low_visibility_recall | 0.502443 ± 0.032531 | 0.511638 ± 0.020358 | 0.592241 ± 0.049904 | +0.080603 [+0.017817, +0.143390] | 5/5 positive |
| high_visibility_recall | 0.742724 ± 0.032257 | 0.742229 ± 0.032110 | 0.767926 ± 0.030333 | +0.025697 [-0.019558, +0.070951] | 3/5 positive |
| boundary_f1 | 0.818046 ± 0.013828 | 0.819265 ± 0.030488 | 0.840461 ± 0.035310 | +0.021195 [-0.018546, +0.060936] | 4/5 positive |
| false_positive_pixels | 5964.400000 ± 575.126769 | 5756.400000 ± 495.685687 | 7181.800000 ± 871.054935 | +1425.400000 [+442.287251, +2408.512749] | 5/5 positive |
| negative_image_fp_components | 38.000000 ± 11.247222 | 35.200000 ± 21.993181 | 59.600000 ± 15.899686 | +24.400000 [-6.933262, +55.733262] | 4/5 positive |
| negative_group_fp_components | 37.800000 ± 11.256109 | 35.200000 ± 21.993181 | 59.200000 ± 15.880806 | +24.000000 [-7.886840, +55.886840] | 4/5 positive |

## Held-out internal test

| Metric | U-Net mean ± SD | UE mean ± SD | SR mean ± SD | SR−UE mean [95% CI] | SR−UE direction |
|---|---:|---:|---:|---:|---:|
| average_precision | 0.426254 ± 0.021416 | 0.446323 ± 0.033190 | 0.428729 ± 0.030867 | -0.017595 [-0.086313, +0.051123] | 2/5 positive |
| dice | 0.478895 ± 0.007454 | 0.478163 ± 0.017835 | 0.468288 ± 0.025236 | -0.009875 [-0.052622, +0.032871] | 2/5 positive |
| precision | 0.496741 ± 0.030668 | 0.482461 ± 0.040123 | 0.437215 ± 0.039051 | -0.045246 [-0.117459, +0.026967] | 1/5 positive |
| recall | 0.465674 ± 0.036056 | 0.476196 ± 0.022437 | 0.510272 ± 0.052459 | +0.034075 [-0.022412, +0.090562] | 4/5 positive |
| low_visibility_recall | 0.378013 ± 0.033703 | 0.372869 ± 0.024666 | 0.431165 ± 0.046609 | +0.058296 [+0.001071, +0.115520] | 4/5 positive |
| high_visibility_recall | 0.614286 ± 0.039074 | 0.633343 ± 0.027519 | 0.640829 ± 0.055872 | +0.007486 [-0.055296, +0.070268] | 4/5 positive |
| boundary_f1 | 0.703361 ± 0.022532 | 0.695290 ± 0.034116 | 0.712819 ± 0.012503 | +0.017529 [-0.030626, +0.065685] | 4/5 positive |
| false_positive_pixels | 9337.000000 ± 1759.596261 | 10107.800000 ± 1805.576833 | 13069.000000 ± 2988.940782 | +2961.200000 [-1028.319022, +6950.719022] | 4/5 positive |
| negative_image_fp_components | 133.800000 ± 50.489603 | 134.000000 ± 83.815273 | 206.400000 ± 74.674628 | +72.400000 [-83.760167, +228.560167] | 4/5 positive |
| negative_group_fp_components | 98.800000 ± 31.538865 | 103.200000 ± 56.291207 | 151.400000 ± 35.955528 | +48.200000 [-35.469176, +131.869176] | 4/5 positive |

## Corrected-versus-original manifest sensitivity

Mean-effect direction preserved for 18/27 available metric/contrast combinations.
Changed directions: average_precision/sr_minus_ue, dice/sr_minus_ue, dice/sr_minus_unet, precision/sr_minus_ue, low_visibility_recall/ue_minus_unet, boundary_f1/ue_minus_unet, boundary_f1/sr_minus_ue, false_positive_pixels/sr_minus_ue, negative_group_fp_components/sr_minus_ue.

The test set is held out under the frozen workflow, but it is an internal retrospective set rather than an independently blinded external cohort.