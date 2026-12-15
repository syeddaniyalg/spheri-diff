# Pilot Models

This page lists the two models of the pilot experiment, their sizes, and the design choices that the sources leave open. Parameter counts are measured from the code for 25 channels, 10 auxiliary channels, 5 frames and the 32 x 64 grid.

## WIND baseline

The WIND model is written from the published description and the public repository, in our own files under `src/spheridiff/models/wind/`. It is a U-ViT with four levels (two residual convolution levels and two transformer levels), one skip per level, a learned constant in place of a noise embedding, and 3D rotary embeddings in the transformer levels.

| Name | Widths | Blocks per level (plus middle) | Parameters |
|---|---|---|---|
| `wind_s` | 64, 128, 128, 128 | 1, 1, 1 (plus 1) | 3.01M |
| `wind_m` | 64, 128, 256, 256 | 1, 1, 1 (plus 1) | 7.34M |
| `wind_l` | 64, 128, 256, 512 | 1, 1, 1 (plus 1) | 12.24M |

Common settings: embedding width 64, 4 heads, patch size 1, 32 normalisation groups. The full-size configuration of the same code has about 458M parameters, which agrees with the published count.

The resampling layers require that each width divides four times the width above it, and the residual levels require widths divisible by 32. The earlier draft widths (64, 96, 128, 192) violate the first rule, so they were replaced.

## SpherIDiff

SpherIDiff is implemented in `src/spheridiff/models/spheridiff/`. A block applies a spectral stage, a channel MLP and a temporal attention across the frames. The spectral stage transforms each channel to spherical harmonics, mixes the coefficients with one weight matrix that is shared over channels and frames, and transforms back. The input is band-limited once and the noise is isotropic in the spectral domain.

| Name | Widths | Blocks | Parameters |
|---|---|---|---|
| `spheridiff_xs` | 64, 128, 64 | 2 | 0.27M |
| `spheridiff_s` | 32, 64, 64, 64, 32 | 4 | 0.35M |
| `spheridiff_m` | 64, 128, 128, 128, 64 | 4 | 0.60M |
| `spheridiff_b4` | 128, 256, 256, 256, 128 | 4 | 1.60M |

The smaller variants (`xs`, `s`, `m`) keep the shape of `spheridiff_b4` (widths in the ratio 1, 2, 2, 2, 1, or 1, 2, 1 for two blocks) and every width is a power of two, so that the scaling series changes only the size. For the 32 x 64 grid, L = 16, so K = 256 and each spectral weight has 65,536 parameters. Pretraining uses the whole sphere, so the Slepian projection is the identity and is not applied.

The proposal leaves some details open. The implementation uses these choices:

- Each of the three stages of a block is preceded by an RMS normalisation and added back as a residual. When the width changes, the MLP residual uses a bias-free linear shortcut.
- The auxiliary channels are concatenated to the noisy input before the uplift.
- Branch outputs and the final downlift are initialised to zero, as in the WIND blocks, so the model starts as the zero function.
- Temporal attention has 4 heads and a rotary embedding over the frame index.
- The spectral transform runs in 32-bit precision.

## SpherIDiff at band limit 31

With L = 16, the band-limited target leaves part of every field out of reach. On one training year, the normalised RMSE of the data against its own band-limited version is about 0.27 at L = 16 and about 0.10 at L = 31. Three amendments make L = 31 possible within a small parameter budget. Each is a configuration option, so the configurations above keep the original model.

| Option | Where | Values |
|---|---|---|
| Band limit and analysis | `sphere: bandlimit, analysis` | `31`, `least_squares` (default: grid limit, `quadrature`) |
| Spectral weight | `architecture: rank` | `32` (default: none, dense weight) |
| Grid of the blocks | `architecture: internal_grid` | `gauss` (default: `data`) |
| Transform in the blocks | `architecture: transform` | `dense` (alternative: `separable`) |

- **Least-squares analysis.** On the equiangular grid with poles, quadrature supports only L = 16. At L = 31 (K = 961), the analysis is fitted by weighted least squares, with the Clenshaw-Curtis weights as row weights. The system has full rank, with a condition number of about 2.4, and synthesis followed by analysis gives the identity. The diffusion process uses the same transform, so the input is band-limited once at L = 31 and the spectral noise has K = 961 coefficients.
- **Diagonal plus low-rank weight.** Each block uses W = D + P Q^T, with D diagonal and P, Q of size K x r, which gives K + 2Kr parameters per block in place of K^2. D and Q start at zero, so the stage starts as the zero map, and P starts with small random values so that both factors receive gradients. The weight remains a full-rank K x K matrix. Its dense form (`dense_weight`) is what regional fine-tuning receives, so the Slepian projection U_M^T W U_M and the low-rank update W_0 + A B apply unchanged. A test checks that the structured weight and its dense form give the same output.
- **Internal Gauss grid.** The blocks run on a 32 x 64 Legendre-Gauss grid, where quadrature is exact up to L = 32. The merged input (noisy and auxiliary channels) is moved onto this grid once before the uplift, and the output back onto the data grid after the downlift. Both moves are exact for fields band-limited at L = 31. The noisy input is band-limited by construction, while the auxiliary channels are band-limited by the move.
- **Transform in the blocks.** The configurations use dense matrices on the Gauss grid. A separable form is also implemented: a Fourier transform along longitude followed by a Legendre contraction for each order, as in the spherical harmonic transform of torch-harmonics. A test checks that it gives the same coefficients and fields as the dense matrices. In a local test on the RTX 4050 (b4, batch size 8), it took 0.41 s per step against 0.34 s for the dense form and used more memory, because at this grid size the cost is set by memory traffic rather than arithmetic. It is therefore not used in the configurations.

| Name | Widths | Blocks | Parameters |
|---|---|---|---|
| `spheridiff_l31_xs` | 64, 128, 64 | 2 | 264,987 |
| `spheridiff_l31_s` | 32, 64, 64, 64, 32 | 4 | 335,901 |
| `spheridiff_l31_m` | 64, 128, 128, 128, 64 | 4 | 587,805 |
| `spheridiff_l31_b4` | 128, 256, 256, 256, 128 | 4 | 1,589,277 |

With a dense weight at L = 31, the same sizes would have about 1.99M, 3.78M, 4.03M and 5.03M parameters. The arithmetic of the spectral stage grows with K whatever the form of the weight, so a step at L = 31 is expected to take longer than at L = 16. The speed on the T4 has not been measured.

## Pooled SpherIDiff

The pooled model (`spheridiff_pooled`, in `src/spheridiff/models/spheridiff/pooled.py` and `levels.py`) runs its blocks at several resolution levels, as the levels of a U-Net, to reduce the training time.

- **Levels.** Each level is an equiangular grid with poles of half the height and width of the level above (32 x 64, 16 x 32, 8 x 16, 4 x 8). Its band limit is the largest degree for which the least-squares fit has full rank, min(H - 1, W/2), which gives L = 31, 15, 7 and 3.
- **Pooling.** Going down, the field is analysed at the finer band limit, the degrees below the coarser band limit are kept, and the result is synthesised on the coarser grid. Going up, the coarse field is synthesised on the finer grid and added to the skip connection of that level. The width doubles at each level down.
- **Blocks.** One block per level on the way down, one at the bottom, and one per level on the way up. Each block is the SpherIDiff block with the transform of its level.
- **Precision.** With `spectral_precision: fp16`, the spectral stages and the pooling run in 16-bit precision. In a test on the RTX 4050 over 1,000 steps, this left the validation error unchanged to within 0.001 and reduced the time per step by 25% (3 levels) and 43% (4 levels).

| Name | Levels | Widths | Spectral weight | Parameters |
|---|---|---|---|---|
| `spheridiff_pooled3_dense` | 3 | 64, 128, 256 | dense | 2,658,238 |
| `spheridiff_pooled3_rank32` | 3 | 64, 128, 256 | D + P Q^T, r = 32 | 864,910 |
| `spheridiff_pooled4_dense` | 4 | 32, 64, 128, 256 | dense | 2,674,448 |
| `spheridiff_pooled4_rank32` | 4 | 32, 64, 128, 256 | D + P Q^T, r = 32 | 882,408 |

On the regional patch (configurations ending in `_regional`), every level uses the Slepian basis of the patch at its own band limit: L' = 120 at the finest level, the least-squares limit of the 1.5 degree grid, and half of it at each coarser level. The coarser patch levels have their points at the centres of 2 x 2 blocks of the level above. Slepian bases at different band limits are not nested, so regional pooling is a least-squares projection onto the Slepian functions of the coarser level. The Slepian functions are computed with the reproducing kernel of the band-limited space on a 64 x 64 Gauss quadrature of the patch (`KernelSlepianTransform`), which avoids an eigenvalue problem of size K' x K' and gives the same functions as the earlier construction.

### Options of the pooled model

Three further options of `spheridiff_pooled` each change one part of the model. They are off by default.

- **`degree_filters`.** Every spectral stage gains one value per degree and channel, kappa_c(l), so that channel c is mixed with W + diag(kappa_c(l)). The values start at zero. On the regional patch, each channel has its own frozen restricted matrix U_M^T (W + diag(kappa_c)) U_M, and the trainable update stays shared over the channels.
- **`noise_conditioning`.** The network receives the noise level of every frame. An embedding of the level is added to the features after the uplift, with a zero-initialised output layer. The training loss and the DDIM sampler pass the levels to the model before each call, with level zero for clean context frames. This departs from WIND, which infers the noise level from the data.
- **`coefficient_filters`.** As `degree_filters`, but with one value per coefficient and channel, kappa_c(l, m), so that the filter also depends on the order m. It stays symmetric under rotations about the polar axis. The two filter options exclude each other.
- **`space_time_attention`.** At the coarsest level, the temporal attention at each point is replaced by one attention over all points and frames of that level, with the same weights and the rotary embedding over the frame index.

| Name | Option | Parameters |
|---|---|---|
| `spheridiff_pooled3_filters` | `degree_filters` | 2,669,886 |
| `spheridiff_pooled3_noise` | `noise_conditioning` | 2,662,526 |
| `spheridiff_pooled3_spacetime` | `space_time_attention` | 2,658,238 |
| `spheridiff_pooled3_noise_coeff` | `noise_conditioning` and `coefficient_filters` | 2,925,310 |

### Local processing

Two further models add local processing to the pooled SpherIDiff. Both keep the spectral stages, the spectral pooling and the noise conditioning, and every added part has a zero-initialised output.

- **Spherical convolution (`spherical_convolution`).** A residual stage at the end of the two blocks of the finest level applies a discrete-continuous convolution on the sphere (`src/spheridiff/models/spheridiff/local.py`). Its four basis functions depend on the geodesic distance r and the direction phi from each point: a central hat max(0, 1 - r/s), a ring hat centred at s, and the ring hat multiplied by cos(phi) and sin(phi), with s = 180/31 degrees, one cell of the global grid. Each basis function is divided by its continuous integral and each input point is weighted by its area, so the operator is the same on the global grid and on the regional patch; on a constant field the central function returns about 1 on both. It is computed as a sparse matrix product.
- **Hybrid (`spheridiff_hybrid`, `src/spheridiff/models/spheridiff/hybrid.py`).** A U-ViT in the style of WIND with a spectral stage at every level. The two finer levels use the residual convolution blocks of the WIND implementation and the coarsest level its Transformer block, with attention over all points and frames and conditioning per token. The noise level of every frame conditions the normalisation of these blocks. The spectral weight of a level is shared by the blocks on the way down and up, and width changes are linear maps applied on the coarser grid.

| Name | Parameters | Share in spectral weights | Share in convolution and Transformer blocks |
|---|---|---|---|
| `spheridiff_pooled3_disco` | 2,958,206 | about 63% | about 1% (the spherical convolutions) |
| `spheridiff_hybrid` | 2,685,308 | about 37% | about 60% |

In a timing test on the RTX 4050 at batch size 16, a training step took 0.153 s for the pooled model with noise conditioning and coefficient filters, 0.195 s with the spherical convolution and 0.125 s for the hybrid.

### Per-degree channel mixing

With `channel_knots`, the spectral stage of every block mixes channels instead of coefficients (`DegreeChannelMixing` in `src/spheridiff/models/spheridiff/spectral.py`). For coefficients f of degree l and order m, the output is f_lm A(l) + (m/L) f_l,-m B(l), where A(l) and B(l) are width x width matrices.

- **Isotropic part.** A(l) mixes the channels with a matrix that changes with the degree.
- **East-west part.** In real harmonics, f_l,-m paired with m is the longitude derivative of the field divided by L, so B(l) acts on the east-west gradient. A test checks this against a finite difference.
- **Knots.** A(l) and B(l) are interpolated with hat functions from `channel_knots` values spread evenly over the degrees, or one per degree when the band limit is smaller (7 at the coarsest level). All values start at zero.
- **No mode mixing.** The option excludes the dense weight, its rank and the filters.

On the regional patch (`pretrained_degrees` gives the pre-trained band limit of each level), the operator of each knot is restricted to the Slepian basis of the level, U_M^T D_k U_M for A and U_M^T D_k Z U_M for B, with D_k the knot weights per degree and Z the east-west swap. The pre-trained knots are frozen and are zero above the pre-trained band limit. New knots, as many as the pre-trained ones, cover the degrees from the pre-trained band limit to L' - 1, and the first one sits at the first unseen degree, so every degree is covered by weights that sum to one. The new knots and an M x M update dG start at zero and are trained, together with the pointwise layers, the attention and the spherical convolution.

| Name | Spectral stage | Parameters | Trainable in fine-tuning |
|---|---|---|---|
| `spheridiff_pooled3_channel` | channel mixing, 8 knots, with noise conditioning and the spherical convolution | 2,415,897 | 2,481,140 |

### Spectral gradients

With `gradient_mixing` (together with `channel_knots`), the spectral stage of every block is `DegreeGradientMixing` in `src/spheridiff/models/spheridiff/gradient.py`. With L the band limit of the pre-trained level, h the field filtered as f_lm b(l), and the east and north gradients scaled as d_lambda / (L cos phi) and d_phi / L, the output is the synthesis of f (A(l) + diag a(l)) plus grad_x(h) M_x plus grad_y(h) M_y.

- **A(l).** Channel mixing per degree from the knots, as in channel mixing. The east-west term B(l) is removed.
- **a(l).** A free value per degree and channel, which loosens the smoothness of the knots. It starts at zero.
- **b(l).** A filter per knot and channel before the gradients. It starts at one, because b and M multiply each other and would never learn if both started at zero.
- **M_x and M_y.** Width x width mixings of the two gradient fields. They start at zero, so the block starts as channel mixing without the east-west term.
- **Gradients.** The derivative tables come from a Legendre recurrence that also carries d P_lm / d phi and P_lm / cos phi (`legendre_with_slopes`), so both gradients are exact at the grid points and finite at the pole rows, where the exact values are used. On the patch, they come from the derivative of the reproducing kernel of the Slepian functions (`gradients_at`). Tests check both against finite differences.

With `auxiliary_injection`, the 10 auxiliary channels (static fields, position and time) are pooled to every level and added to the hidden layer of each channel MLP through a bias-free linear map that starts at zero.

On the patch, A, a and b are restricted to the Slepian basis of each level (A and b through the knot operators, a through the projection onto each degree). The pre-trained knots, a, b, M_x and M_y are frozen. The new knots of A and b above the pre-trained band limit, the new values of a and the update dG start at zero and are trained, together with the pointwise layers, the attention and the spherical convolution.

| Name | Spectral stage | Parameters |
|---|---|---|
| `spheridiff_pooled3_gradient` | channel mixing with exact east and north gradients, auxiliary re-injection, noise conditioning and the spherical convolution | 1,816,345 |

### Space-time coupling

With `space_time_mixing` (together with `channel_knots`), the spectral stage of every block adds a term that couples the frames (`SpaceTimeTerm` in `src/spheridiff/models/spheridiff/spacetime.py`). For target frame t and source frame s with lag t - s in -4 to 4 (6-hour steps), frame t receives rho_(t-s)(l) R(m omega(l) (t - s)) f_s, gated by gamma(k_t, k_s), summed over s different from t.

- **Rotation.** R rotates each pair of cosine (order +m) and sine (order -m) coefficients by m omega (t - s), which shifts the field east by omega (t - s) exactly. A test checks this against the field evaluated at shifted longitudes. Order 0 is only scaled.
- **Coupling and speed.** rho (per lag, knot and channel) and omega (per knot and channel) are interpolated from the degree knots. Both start at zero, so the term starts switched off.
- **Gate.** gamma = alpha(k_s)^2 / (alpha(k_s)^2 + sigma(k_s)^2) times sigmoid(u k_t + v k_s + w), with the rectified schedule of the diffusion process, so a source frame of pure noise contributes nothing. The model needs the noise level of every frame and raises an error when it is missing.
- **Placement.** The term is added to the main coefficient output of the spectral stage, in parallel and before synthesis, and needs no extra transforms. It is computed with one fused multiply-add per source frame.

On the patch, the coupling, the speed and the gate are frozen, and the term is restricted once to the Slepian basis of each level, G = U_M^T D U_M from the degrees below the pre-trained band limit. A trainable update dG_st in the Slepian basis, scaled by a trainable value per lag (starting at one), is added; dG_st starts at zero.

| Name | Base | Parameters |
|---|---|---|
| `spheridiff_pooled3_channel_st` | `spheridiff_pooled3_channel` | 2,462,745 |
| `spheridiff_pooled3_gradient_st` | `spheridiff_pooled3_gradient` | 1,863,193 |

In a timing test on the RTX 4050 at batch 16, the term adds about 38% to the time per step of each base model.

## Scale-Matched SpherIDiff

The Scale-Matched model (`spheridiff_scaled`, in `src/spheridiff/models/spheridiff/scaled.py`) keeps per-degree channel mixing as its spectral operator and places the other operations at the scale where they are useful. It has three levels with the band limits 31, 15 and 7 and the widths 64, 128 and 256.

| Level | Block |
|---|---|
| 0 | channel mixing, local spherical convolution, channel MLP (ratio 2) |
| 1 | channel mixing, channel MLP, temporal attention per point |
| 2 | channel mixing (one knot per degree), channel MLP, space-time attention |

- **Skips.** The skip of each level is added before the decoder block. In the pooled model it is added after the block, so the fine decoder block did not see the encoder features.
- **Widths.** Width changes are linear maps on the coarser grid, so every stage of a level runs at the width of that level.
- **Conditioning.** The noise level of every frame conditions the channel MLP of every block through a scale and a shift that start at zero.
- **Noise and target.** The model uses the complete noise and the raw data as target, so its output is not limited to the band.
- **Space-time attention.** At the coarsest level, the attention runs over all points and frames, and the score of every key is shifted by the logarithm of its area, which makes the attention a quadrature of an integral over the sphere.
- **Local convolution.** The local convolution has a fixed radius in degrees. On the regional patch, each kernel is renormalised over its support inside the patch, so the centre and ring functions sum to one at the edges.
- **Implementation.** Activations are stored with the points first, so every spherical transform and every pooling is one matrix product. The norms run in the precision of their input, the local convolution gathers a window of latitude rows and applies one batched product, and the attention per point uses plain matrix products. Tests check each of these against the earlier implementation. Separable transforms (a Fourier transform in longitude and a Legendre product per order) were tested and give the same operator, but on the 32 x 64 grid they were slower than the dense matrices, so the dense matrices are kept.

| Name | Parameters | Trainable in fine-tuning |
|---|---|---|
| `spheridiff_scaled` | 2,602,585 | 1,062,068 (`slepian_and_pointwise`) |

On the patch, every spectral stage restricts the frozen knots to the Slepian basis of its level and adds an M x M update, with M = 175, 44 and 11. No new knots are trained, and the local convolution is frozen, so all spatial adaptation happens in the Slepian basis.

## Scale-Matched SpherIDiff v3

Version 3 (`spheridiff_scaled_v3`, in `src/spheridiff/models/spheridiff/scaled_v3.py`) keeps the levels, widths and band limits of the Scale-Matched model and changes how information moves between levels.

| Level | Block |
|---|---|
| 0 | one decoder block: channel mixing and local spherical convolution under one shared norm, channel MLP |
| 1 | down block: channel mixing, channel MLP. Up block: the same, with temporal attention per point |
| 2 | channel mixing (one knot per degree), channel MLP, space-time attention |

- **Two-path pooling.** Each pooling adds the spectral truncation to the coarser band and a strided convolution with the fixed physical kernel of the local stage, evaluated at the coarse points with the fine points as quadrature. The kernel spacing follows the band limit of the finer level. Unpooling adds spectral synthesis and the transposed kernel. A test checks that the two paths together keep every physical degree of freedom of the 32 x 64 grid (rank 1,922 of 2,048, where the missing directions are the repeated points of the two pole rows).
- **Level 0.** The encoder block at level 0 is removed, because its pooled output was truncated to the coarser band. The uplifted input feeds both the skip and the pooling.
- **Temporal attention.** The option `frame_attention` places temporal attention per point in no level-1 block, in the up block only, or in both. The default is the up block. In 1,000-step runs on the RTX 4050, the model without it learned as slowly as WIND-S at first, and the up block alone recovered almost all of the gain of both blocks at a lower cost.
- **Fine-tuning.** On the patch, every spectral stage adds two new degree knots above the pre-trained band to the M x M Slepian update. The adaptation `delta_and_pointwise` trains these, the pointwise layers and the channel weights of the fixed kernels.

| Name | Parameters | Trainable in fine-tuning |
|---|---|---|
| `spheridiff_scaled_v3` | 2,757,529 | 1,694,419 (`delta_and_pointwise`) |

In a test on the RTX 4050 at batch 16, a training step took 0.082 s, against 0.094 s for WIND-S.

## Wiener SpherIDiff

The Wiener SpherIDiff (`spheridiff_wiener`, in `src/spheridiff/models/spheridiff/wiener.py` and `gaussian_prior.py`) splits the denoiser into a closed-form Gaussian prior and a small trained network. The output is the prior estimate plus the network correction, and the last layer of the network starts at zero, so the model starts as its prior.

### Gaussian prior

The prior is the posterior mean of a Gaussian model of the band-limited coefficients, given the noisy state at its noise levels. It has no trained parameters. Its statistics are estimated once from 4,000 windows of the training years by `scripts/gaussian_prior.py`.

| Part | Modes | Covariance |
|---|---|---|
| Markov blocks | degrees below 20: each zonal mode, and each pair of orders plus and minus m of one degree | a state covariance and a 6-hour propagator over all channels (and both members of a pair), which give the covariance of the five frames as a linear inverse model |
| Kronecker blocks | degrees 20 and above, each mode on its own | one covariance over frames times one covariance over channels, shared by all modes of a degree |
| Above the band | the part of the grid that the band limit cannot represent | a scalar Wiener gain per point and channel |

- **Size.** The global prior holds 1.20 million fixed values, and the regional prior holds 0.25 million. Above the cut-off degree, the storage grows linearly with the band limit.
- **Choice of structure.** On the validation year, with statistics from 2017 to 2019, the forecast error of the prior alone was 0.304 with full covariances (15.1 million values), 0.307 with a rank-64 covariance per mode group (7.9 million), and 0.314 with this structure. A single Kronecker product per group gave 0.330, and a diagonal covariance above degree 16 gave 0.346.
- **Exact solve.** Training draws the noise levels in the two patterns that the sampler uses: all frames at one level, or a clean first frame and one level for the other frames (`levels: shared`). For these patterns, both kinds of blocks use a factorisation of the pencil of the covariance and the noise that is computed once on the CPU when the model is built, so a step needs only matrix products on the GPU. The Kronecker blocks are factorised in the eigenbasis of their channel covariance, as small systems over the frames. Any other pattern falls back to a direct solve on the CPU. No matrix factorisation runs on the GPU, because the PyTorch build on the Kaggle T4 GPUs failed on them (`no kernel image is available for execution on the device`).
- **Regional form.** On the South Asia patch, the same Markov blocks are estimated for each Slepian function at the regional band limit 120. Fine-tuning replaces the global prior with the regional one and transfers the network weights. The zero-shot model on the patch therefore uses regional statistics in its prior, and only its network is unadapted.

### Network

The network is SpherIDiff v3 without the east-west channel term (`east_west: false`), in two sizes: `spheridiff_wiener` with the widths 32, 64 and 64 and no temporal attention at level 1, and `spheridiff_wiener_wide` with the widths 48, 96 and 96 and temporal attention in the level-1 up block. It receives the prior estimate as extra auxiliary channels. MMPS uses the identity covariance for this model (`guidance: identity`). In the screens, it gave lower errors than the complete-noise covariance on all four spatial tasks (for example 0.430 against 0.449 for spatial downsampling with the widths 32, 96 and 96).

| Name | Trained parameters | Fixed prior values | Trainable in fine-tuning |
|---|---|---|---|
| `spheridiff_wiener` | 275,161 | 1,204,675 | 234,003 (`delta_and_pointwise`) |
| `spheridiff_wiener_wide` | 625,721 | 1,204,675 | not yet measured |

In the 5,000-step screens on the RTX 4050 (training years 2017 to 2019), a training step took 0.059 s for the small size and 0.088 s for the wide size, against 0.120 s for WIND-S, and the validation forecast error after 5,000 steps was 0.320 and 0.299 against 0.422. The model was ahead on the forecast and the temporal tasks, and behind WIND-S by 0.01 to 0.05 on the spatial tasks.

## Speed notes

A profile on the pilot sizes showed that SpherIDiff was limited by memory traffic of element-wise operations on its full-resolution tensors, not by arithmetic. Two changes that keep the mathematics the same were applied: the RMS normalisation uses the fused `torch.nn.functional.rms_norm` when it exists (with the original formula as a fallback), and the five-frame temporal attention is written as two small `einsum` products with a rotary embedding on the frame axis. In a local test they gave about 1.95 times the training speed with the same outputs (relative difference 8e-7 in fp32, and no added error in fp16 beyond the fp16 error of the original). The spectral stage still runs in fp32. Running it in fp16 would be faster still, with a small extra error, and was not adopted.

## Size comparison

The compute per parameter differs between the models. SpherIDiff applies its channel layers at every grid point without downsampling, so its forward cost is several times that of `wind_s` at a lower parameter count. Parameters, measured speed and training time are all reported.
