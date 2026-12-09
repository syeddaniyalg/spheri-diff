# Session Archive: From Pooled SpherIDiff to Scale-Matched v3

Date: 2026-12-09. This file summarises one long working session. The full transcript was exported to `C:\Users\Syed Daniyal\Downloads\session-export-1796841740498.zip`.

## Contents

1. Variant names used in the session
2. Results of the earlier variants
3. Three-axis view against WIND
4. Theory and diagnosis of Scale-Matched v1
5. Speed work on v1
6. Results of v1 on Kaggle
7. Diagnosis after v1 and the design of v3
8. Smoke tests of v3
9. Final decision and open items
10. Files and state of the repository

## 1. Variant names

The repository names were mapped to short names: backbone, spectral operator, additions.

| Repository name | Short name |
|---|---|
| `spheridiff_xs/s/m/b4` | Flat16-Dense · XS/S/M/B4 |
| `spheridiff_l31_*` | Flat31-LR32 · size |
| `pooled3_dense`, `pooled4_dense` | Pool3-Dense, Pool4-Dense |
| `pooled3_rank32`, `pooled4_rank32` | Pool3-LR32, Pool4-LR32 |
| `pooled3_filters` | Pool3-Dense+κℓ |
| `pooled3_noise` | Pool3-Dense · N |
| `pooled3_spacetime` | Pool3-Dense · GAttn |
| `pooled3_noise_coeff` | Pool3-Dense+κℓm · N |
| `pooled3_disco` | Pool3-Dense+κℓm · N · Conv |
| `hybrid` | Hybrid-Dense+κℓ · N |
| `pooled3_channel` | Pool3-ChanMix · N · Conv |
| `pooled3_gradient` | Pool3-GradMix · N · Conv |
| `pooled3_channel_st`, `pooled3_gradient_st` | ChanMix · ST, GradMix · ST |
| `pooled3_channel_complete` | Pool3-ChanMix · N · Conv · CN |
| `hybrid_channel` | Hybrid-ChanMix · N |

N is noise conditioning. Conv is the DISCO spherical convolution. GAttn is global space-time attention. ST is the rotation coupling between frames. CN is complete noise.

## 2. Results of the earlier variants

Global test year 2021, protocol `final_v1`, 25k steps. "fc" is the forecast nRMSE, and "tasks" is the mean nRMSE of the six guided tasks.

| Model | Params | fc | tasks |
|---|---|---|---|
| Pool3-Dense | 2.66M | 0.555 | 0.419 |
| Pool3-Dense+κℓm · N · Conv | 2.96M | 0.485 | 0.388 |
| Pool3-ChanMix · N · Conv | 2.42M | 0.499 | 0.373 |
| Pool3-GradMix · N · Conv | 1.82M | 0.490 | 0.371 |
| ChanMix · ST | 2.46M | 0.471 | 0.372 |
| WIND-S 25k | 3.01M | 0.459 | 0.338 |
| WIND-M 25k | 7.34M | 0.425 | 0.322 |

Main lessons: channel mixing per degree beat mode mixing, the spherical convolution was the first clear gain on the tasks, and ST helped forecasting only.

## 3. Three-axis view against WIND

The axes are accuracy, compute time and parameters, all relative to WIND-S at 25k steps. Before this session, every SpherIDiff variant was 3 to 10% worse in error and 1.2 to 3.6 times slower than WIND-S, while using fewer parameters.

## 4. Theory and diagnosis of Scale-Matched v1

- **Wiener argument.** For an isotropic Gaussian field, the optimal linear denoiser is a channel-mixing matrix per degree that depends on the noise level. ChanMix with noise conditioning has exactly this form, which explains why it beat mode mixing.
- **Band-limit floor.** The band-limited target left a floor of about 0.10 nRMSE against the raw data. A later check showed that trained WIND-S also has about 0.097 above the band in forecasting, so the floor is not what separates the models in forecasting.
- **Decoder flaw.** The pooled model added the skip after the up block.
- **Scale-Matched v1** (`spheridiff_scaled`): three levels (31/15/7), skip before the block, complete noise with the raw target, FiLM noise conditioning, no temporal attention at level 0, and area-weighted space-time attention at the coarsest level.
- **Fine-tuning rule** (`slepian_and_pointwise`): train dG and the pointwise layers only, with no new knots (1.06M trainable).

## 5. Speed work on v1

The step time was brought from 0.190 s to 0.0956 s on the RTX 4050, against 0.094 s for WIND-S, with unchanged mathematics:

- points-first layout `[N, B, T, w]`,
- norms in fp16,
- a windowed local convolution,
- plain matrix products for attention over 5 frames.

Separable FFT and Legendre transforms were implemented exactly but were slower at 32 × 64, so dense transforms were kept.

## 6. Results of v1 on Kaggle (`scale_matched_results.zip`)

| Model | Params | fc | CRPS | tasks | Temporal reconstruction | Regional fc |
|---|---|---|---|---|---|---|
| Scale-Matched v1 | 2.60M | 0.460 | 0.230 | 0.384 | 0.332 | 0.437 |
| Control (ChanMix + CN) | 2.42M | 0.468 | 0.239 | 0.380 | 0.263 | 0.409 |
| WIND-S 25k | 3.01M | 0.459 | 0.232 | 0.338 | 0.248 | 0.406 |

On the T4, v1 took 0.124 s per step against 0.107 s for WIND-S, and its global evaluation took 1,479 s against 853 s. The result was a tie on forecasting, behind on the tasks and on the patch. The control showed that complete noise alone gives a large gain.

## 7. Diagnosis after v1 and the design of v3

- **Main cause.** Spectral truncation pooling discards about 75% of the coefficients at each level, so fine detail never reaches the levels where frames interact. WIND's pooling (`pixel_unshuffle` plus a convolution) keeps this detail. The gap was largest on the temporal tasks.
- **Regional cause.** About 163 of the 175 level-0 Slepian modes on the patch belong to new scales, and dG, which is shared across channels, cannot mix channels per scale.
- **v3 design** (`spheridiff_scaled_v3`):
  - Two-path pooling, spectral truncation plus a strided DISCO convolution with fixed physical spacing. It is lossless for every physical degree of freedom: rank 1,922 = 2,048 − 2 × 63 pole-row duplicates.
  - One level-0 decoder block with a shared norm.
  - No encoder level-0 block.
  - 2 new Slepian knots per level in fine-tuning.
- **Consistency.** Every operator is pointwise, spectral with absolute-degree weights, or a fixed physical kernel. New spatial capacity in fine-tuning lives only in Slepian space.

## 8. Smoke tests of v3 (1,000 steps, 2017 to 2019, same settings)

| Variant | Params | Step (synthetic) | Val fc @1000 | Temporal reconstruction | Test fc (21 frames) |
|---|---|---|---|---|---|
| v3, no level-1 attention | 2.69M | 0.0735 s (0.78×) | 0.641 | 0.724 | 0.645 |
| **v3, level-1 attention in the up block** | **2.76M (0.92×)** | **0.0816 s (0.87×)** | **0.453** | **0.436** | 0.667 |
| v3, level-1 attention in both blocks | 2.82M | 0.0892 s (0.95×) | 0.446 | 0.419 | 0.718 |
| v1 | 2.60M | 0.0972 s | 0.455 | 0.452 | 0.620 |
| WIND-S | 3.01M | 0.0935 s | 0.650 | 0.735 | 0.649 |

Without level-1 attention, v3 learned as slowly as WIND early on. Local temporal attention at level 1 restored fast learning.

## 9. Final decision and open items

- **Final:** v3 with `frame_attention: up`.
- **Not yet implemented, by the user's instruction:**
  - set `frame_attention: up` in `spheridiff_scaled_v3.yaml` and `spheridiff_scaled_v3_regional.yaml`,
  - update the parameter counts in `tests/test_scaled_v3.py`,
  - build the 25k Kaggle notebook as for v1.
- **Open risk:** the 21-frame test rollout at 1,000 steps (0.667 against 0.649 for WIND-S). Watch it in the 25k run.
- **Git:** nothing from this part of the session is committed. Git actions need explicit permission.

## 10. Files and state of the repository

Uncommitted changes at the end of the session:

- Modified: `src/spheridiff/models/registry.py`, `src/spheridiff/models/spheridiff/scaled.py` (the regional spectral stage takes `new_knots`), `src/spheridiff/models/spheridiff/spectral.py` (configurable number of new knots).
- New: `src/spheridiff/models/spheridiff/scaled_v3.py`, `tests/test_scaled_v3.py`, `configs/model/spheridiff_scaled_v3.yaml`, `configs/model/spheridiff_scaled_v3_regional.yaml`, `configs/experiments/pilot_scaled_v3.yaml`, `configs/experiments/finetune_scaled_v3.yaml`.
- Smoke configs and runs are in the session scratchpad only and are not part of the repository.
