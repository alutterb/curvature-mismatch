# A linear readout on a curved representation manifold: an animation

An interactive 3-D animation of the intuition behind the curvature probe. An affine probe fitted by global ridge
regression is linear in the ambient representation coordinates. Restricted to a curved data manifold, its output still
curves, and the curvature comes from the manifold.

| File | What it is |
|---|---|
| `manifold_probe_animation.html` | the interactive animation (plotly.js inlined, works offline) |
| `manifold_probe_animation.mp4` | the same 131 frames as a video, 1280×760 |
| `manifold_probe_animation.py` | the source: the math (numpy only), the figure, the HTML and the video |
| `tests/tools/test_manifold_probe_animation.py` | checks of the math (below) |

A second animation, [Out-of-sample data: bending toward the label](#out-of-sample-data-bending-toward-the-label),
freezes this probe and shows it on new data off M.
A third, [Why a flat probe curves on M: w_T and w_N](#why-a-flat-probe-curves-on-m-w_t-and-w_n), drops to two
dimensions and shows where ⟨w_N, II⟩ comes from.
A fourth, [The probe read along M in 3-D: sheet, wall and w_N](#the-probe-read-along-m-in-3-d-sheet-wall-and-w_n),
lifts the third into three dimensions.

## The mathematical setup

- **Manifold.** M = {x(u, v) = (u, v, f(u, v))} ⊂ R³ with f(u, v) = 0.5u² − 0.25v² + 0.15uv on [−1.3, 1.3]², a
  saddle. (u, v) are its intrinsic coordinates and x ∈ R³ the ambient representation.
- **Label.** y: M → R is a scalar field on M. It is synthetic: an affine function of the ambient coordinates plus a
  term no affine function of x can produce,
  y = 0.6x₁ − 0.5x₂ + 1.2x₃ + 1.0 + 0.25 sin(2.2u) cos(1.6v).
  It is a field defined on M; nothing here says the manifold causes the label.
- **Probe.** ŷ(x) = wᵀx + b, fitted to N = 150 points x_i sampled uniformly on M (seed 0) by plain gradient descent
  on the ridge objective L(w, b) = (1/N) Σ (y_i − wᵀx_i − b)² + λ‖w‖², λ = 10⁻³, step 1/(largest eigenvalue of the
  Hessian of L), from a deliberately poor start w₀ = (−0.6, 0.7, −0.8), b₀ = 0.2. Every frame of stage 4 shows a
  recorded iterate; nothing is interpolated. After 150 steps the iterate equals the closed-form ridge solution
  (w ≈ (0.67, −0.50, 1.19), b ≈ 1.01) and the loss is 0.0110. The sine term stays as a residual.
- **Inherited curvature.** On M the probe reads ŷ(u, v) = w₁u + w₂v + w₃f(u, v) + b. It is linear in x, and it
  curves on M only through f. Its intrinsic (covariant) Hessian is
  K = Hess_M ŷ = ⟨w_N, II⟩,
  where II is the vector-valued second fundamental form of M and w_N the part of w normal to M. For a graph,
  II_ij = f_ij n₃ n with unit normal n = (−f_u, −f_v, 1)/√(1 + |∇f|²), so K_ij = (w·n) f_ij/√(1 + |∇f|²). A w
  tangent to M at a point gives K = 0 there. The label's intrinsic Hessian is H = Hess_M y = ∂²y − Γᵏ ∂_k y, with
  Γᵏ_ij = f_ij f_k/(1 + |∇f|²) the Christoffel symbols of the induced metric. Both are written as 2×2 matrices in the
  coordinate basis (∂_u, ∂_v).
- **Anchor.** At a = x(0.55, 0.75) the fitted probe gives K_a ≈ [[0.39, 0.06], [0.06, −0.20]] while
  H_a ≈ [[−0.08, −0.24], [−0.24, −0.38]]. Along the unit-speed geodesic through a in the ∂_u direction they give
  second derivatives +0.27 and −0.05. The global fit gets the average right. It does not make the probe's curvature
  match the label's at every anchor.

## Visual conventions

- **Blue** is the representation manifold M, with its u, v coordinate lines and the data points x_i. **Orange** is the
  true label y: spikes y_i and the surface through their tips. **Green** is the probe prediction ŷ: spikes ŷ_i and
  its surface. **Red** marks the residual spikes y_i − ŷ_i.
- **Schematic projection.** A label value is drawn as a height along the ambient x₃ direction above its point of M:
  the spike runs from x_i (the reference level y = 0 is M itself) to x_i + 0.5·y_i·e₃. The exact graph of y: M → R
  lives in R⁴, so the orange and green "surfaces" are a projection for display, not an embedding of the graph. The
  figure says this in its caption too.
- **Stages.**
  1. M is drawn, then the data points and coordinate lines appear, then the camera turns.
  2. The label spikes grow and the orange label surface fades in over M.
  3. The untrained probe appears as green spikes and a green surface.
  4. Gradient descent runs. The loss panel fills in, the green spikes move onto the orange ones, the red residuals
     shrink to what the probe cannot fit, and M does not move.
  5. The camera zooms to the anchor a. Local patches of M, y and ŷ and a geodesic cut through a appear. The lower
     right panel plots y and ŷ along that geodesic minus their tangent lines, which leaves the second-order shape, and
     the readout gives H_a, K_a and their values on the geodesic direction.

## Controls

▶ Play, ❚❚ Pause, ↺ Restart, and a timeline slider that jumps to any frame (its readout names the stage). Drag to
rotate the 3-D scene and scroll to zoom whenever playback is paused. The checkboxes above the scene show or hide the
manifold, the label surface, the probe surface and the residual spikes. Legend entries toggle single layers too.

## Running it

The script carries its own dependencies (PEP 723: numpy 2.5.1, plotly 7.1.0, kaleido 1.4.0), so uv runs it in a
throwaway environment. The project's `uv.lock` is left unchanged, which keeps the stored goldens' dependency
fingerprint valid.

```bash
uv run tools/animation/manifold_probe_animation.py --skip-video   # HTML only, a few seconds
uv run tools/animation/manifold_probe_animation.py                # HTML and MP4 next to the script
```

The MP4 needs `ffmpeg` on the PATH and a Chrome for kaleido. If kaleido finds no Chrome, point `BROWSER_PATH` at a
Chrome binary or run `plotly_get_chrome`. The video is rendered on the CPU, about 4 s per frame (some ten minutes). Options:
`--out-dir DIR`, `--fps N` (default about 9, matching the HTML's 110 ms per frame).

To view the result, open `manifold_probe_animation.html` in a browser. Playback needs WebGL.

## Checks

```bash
uv run --no-project --with numpy==2.5.1 --with pytest==9.1.1 python -m pytest -q tests/tools/test_manifold_probe_animation.py
```

The test runs in under a second and needs numpy only. It checks:

- K_a = ⟨w_N, II_a⟩ and H_a against an intrinsic Hessian built from finite differences alone, at four anchors (the
  metric from differences of the embedding, the Christoffel symbols from differences of the metric).
- That a weight tangent to M gives zero probe curvature.
- That gradient descent converges to the closed-form ridge solution without the loss ever increasing, and that the
  animated iterates end there.
- That the geodesic has unit speed and that the second derivative along it equals H_a(γ̇, γ̇) and K_a(γ̇, γ̇).

## Out-of-sample data: bending toward the label

The second animation freezes the probe fitted above and shows it on new data off M. It then shows the paper's
counterfactual result in that setting: probe-facing bending toward the label helps, bending away hurts, and a random
bend of the same strength shows no such asymmetry.

| File | What it is |
|---|---|
| `out_of_sample_probe_animation.html` | the interactive animation (plotly.js inlined, works offline) |
| `out_of_sample_probe_animation.mp4` | the same 136 frames as a video, 1280×760 |
| `out_of_sample_probe_animation.py` | the source; it imports the first script's math and drawing helpers |
| `tests/tools/test_out_of_sample_probe_animation.py` | checks of the math (below) |

### The setup

- **Frozen probe.** ŷ(x) = wᵀx + b is the ridge fit from stage 4 above (w ≈ (0.67, −0.50, 1.19), b ≈ 1.01). It is never
  refit.
- **Out-of-sample sheet.** Near the anchor a = x(0.55, 0.75) the new data lie on a sheet M′ off M,
  x′(u, v) = a + Δ + J s + ½ B(s, s) n, with s = (u − 0.55, v − 0.75), J = (∂_u x, ∂_v x) and n the tangent frame and
  unit normal of M at a, and B a symmetric 2×2 bend. M′ is shifted by |Δ| = 0.4 along n with its component along w
  removed, so w·Δ = 0 and the shift alone changes no prediction. The neighbourhood is 200 points uniform on the disc
  |s| ≤ 0.45.
- **Labels on M′.** Each new point carries the label of its coordinates, y(u, v), the same field as on M. The metric
  of M′ is JᵀJ + (Bs)(Bs)ᵀ, flat to first order at a, so the Christoffel symbols vanish there and the label's intrinsic
  Hessian on M′ is its coordinate Hessian, H′ = ∂²y(a) ≈ [[0.79, −0.11], [−0.11, −0.82]]. It differs from the H_a of
  stage 5 above, which carries the Christoffel term of M's coordinates.
- **What the probe reads.** On M′ the frozen probe is ŷ = ŷ(a) + (Jᵀw)·s + ½ (w·n) B(s, s). Its probe-facing
  curvature at a is K′ = Hess_M′ ŷ = (w·n) B = ⟨w_N, II′⟩, with II′ = B n.
- **The bends.** Each bend is scaled by t: t = +1 keeps it, t = 0 is the flat sheet (the baseline), t = −1 reverses it.
  - *Toward:* B_T = H′/(w·n), so K′ = H′ at t = +1 and K′ = −H′ at t = −1 (away).
  - *Random:* a random symmetric B_R (independent normal entries, off-diagonal variance ½), rescaled so that its
    centred quadratic ½K′(s_i, s_i) on the 200 points has the same norm as the toward bend's.
  - *M's own:* B_M = f_ij/√(1 + |∇f|²), M's scalar second fundamental form at a, so K′ = K_a of stage 5 above.
    This one is computed but not animated; it appears only in the final bar chart.
- **Error.** As in the paper: the local sum of squares SSE = Σ (y_i − ŷ_i − c)² over the neighbourhood, with the
  intercept c refit for each bend, and local R² = 1 − SSE/SST. The green surface and the red residuals in the scene
  include the refit c. Errors are shown as local RMS error, √(SSE/200).

### How it maps to the paper

The paper's counterfactual (ML4PS version, Section 4 and Appendix D) scores each anchor's
neighbours with a local second-order surrogate ŷ_t = c + (tangent readout) + t·q, where q = ½⟨w_S, II^S⟩(u, u) is the
probe's estimated shape term, c is refit for each t, and t = +1 keeps the bend, t = 0 removes it and t = −1 reverses
it. "Help" means t = +1 beats t = 0; "hurt" means t = −1 is worse than t = 0. The random control is a random normal
direction rescaled to the same centred amplitude ‖q_c‖.

On M′ the frozen probe is exactly that surrogate with q = ½K′(s, s). Scaling the bend of M′ by t is scaling q by t;
the test suite checks the identity to 10⁻¹². What the animation simplifies:

- **Out-of-sample framing.** In the paper the data stay on the real manifold and only the surrogate changes ("the
  intervention modifies a local surrogate, not the encoder or manifold"). Here t bends a separate sheet of new data. The
  arithmetic is the same; the picture of data moving off M is an illustration of it.
- **A constructed toward bend.** The paper scales the bend the fitted probe already has. The toward bend
  here is constructed so that K′ = H′, the case the ML4PS paper reads its result as a signature of ("bending toward the
  target's remaining intrinsic curvature"). Its help follows from the surrogate's arithmetic and is no evidence about an
  encoder. The bar for M's own bend is the paper's literal setting on this toy.
- **Least squares.** Least squares fixes much of the counterfactual's outcome in advance, and help implies hurt. The
  toy does not contradict that; it shows what the measurement computes.
- **Codimension one.** In R³ the normal space is one line, so the random control randomises the symmetric matrix B
  rather than a normal direction. In the paper's high-codimension setting a random normal direction contracts II to a
  random element of the same matrix space.

The on-screen caption summarises the first three points.

### What it shows

Every number on screen is computed when the script runs. At a, local RMS error is 0.0772 on the flat sheet, 0.0733
with the toward bend and 0.0932 with it reversed. The random draw shown hurts at t = +1 (0.0929) and helps a little
at t = −1 (0.0736); the stage text says which, from the computed values.

At 512 random anchors uniform on [−1, 1]² (seed 1), each with its own 200 points and random draw:

| bend | t = +1 beats flat | t = −1 worse than flat | median SSE / flat at t = +1, −1 | paper (galaxies) |
|---|---|---|---|---|
| toward (K′ = H′) | 100% | 100% | 0.65, 2.07 | |
| random, matched ‖q_c‖ | 25% | 73% (t = −1 helps at 27%) | 1.33, 1.30 | 22–36% help, 64–80% hurt |
| M's own (K′ = K_a) | 100% | 100% | | 79–99% help, 97–100% hurt |

For the typical error, toward < flat < random < away. Random is not close to flat: a random bend of matched strength
usually costs a little under either sign, as in the paper ("typically harmful under either sign"). It lacks the
asymmetry: its two signs help about equally often. The toy's 100% is cleaner than the paper's 79–99% because its label
is noise-free and smooth and its curvature is exact rather than estimated.

### Stages

1. The fitted probe of the first animation, then a zoom to the anchor a.
2. The flat sheet M′ appears off M, with its points, then the label surface over it (orange), then the frozen probe
   (green) and its residuals (red, drawn ×4). A dark cut through a on M′ runs along the label's most curved direction.
3. t goes from 0 to +1 on the toward bend.
4. t goes from +1 to −1 on the same bend.
5. Back to flat, then a random bend from 0 to +1 to −1.
6. The bar chart of the 512-anchor fractions, with the paper's ranges drawn as black bars next to the random and own
   bends.

The right column shows, from the top: y and ŷ along the cut minus their tangent lines (the second-order shape; the green
curve takes the orange one's shape at t = +1 on the toward bend); the change in local R² against t at a for the toward
bend (purple) and the random bend (grey, dashed), the paper's Figure 1 (ML4PS) for a single anchor; and the bar chart.

Colours follow the first animation: blue M, orange label, green probe, red residuals. New layers are purple (the sheet
M′ and the toward bend) and grey (the random control). The controls are the same: Play, Pause, Restart, the timeline,
and checkboxes for M, M′, the label and probe surfaces on M′ and the residuals.

### Running it and checks

```bash
uv run tools/animation/out_of_sample_probe_animation.py --skip-video   # HTML only, a few seconds
uv run tools/animation/out_of_sample_probe_animation.py                # HTML and MP4 (some ten minutes)
uv run --no-project --with numpy==2.5.1 --with pytest==9.1.1 python -m pytest -q tests/tools/test_out_of_sample_probe_animation.py
```

The tests take a few seconds and need numpy only. They check:

- K′ = ⟨w_N, II′⟩ and H′ against intrinsic Hessians of the sheet built from finite differences alone, at four anchors;
  that the toward bend gives K′ = H′ and its reversal K′ = −H′; that M's own bend gives K_a of the first animation.
- That w·Δ = 0 and that the frozen probe on M′ equals the paper's surrogate ŷ(a) + (Jᵀw)·s + t·q.
- The paper's finite-sample identity SSE(t) − SSE(0) = ‖q_c‖²(t² − 2t·t*), t* = ⟨r₀, q_c⟩/‖q_c‖², for the toward and
  random bends.
- That the random bend matches the toward bend's centred amplitude.
- Over 512 anchors: toward helps at ≥ 95% and its reversal hurts at ≥ 97%; M's own bend helps at ≥ 79% and hurts at
  ≥ 97%; the random bend's two signs help at rates within 0.1 of each other, both below 50%; median errors are ordered
  toward < flat < random (either sign) < away. Three more seeds at 256 anchors repeat the fractions.

## Why a flat probe curves on M: w_T and w_N

The third animation works in two dimensions and shows what ⟨w_N, II⟩ is: the probe is flat in the ambient space, a fixed w
splits into a part along M and a part off M that changes as M turns, and the part off M reads M's bending.

| File | What it is |
|---|---|
| `probe_normal_split_animation.html` | the interactive animation (plotly.js inlined, works offline) |
| `probe_normal_split_animation.mp4` | the same 158 frames as a video, 1280×760 |
| `probe_normal_split_animation.py` | the source; it reuses the first script's controls and video writer |
| `tests/tools/test_probe_normal_split_animation.py` | checks of the math (below) |

### The setup

- **Manifold.** M is an arc of the ellipse x(θ) = (1.6 cos θ, sin θ), θ ∈ [−π/2, π], a curve in R². s is arc length
  along it. Over the arc the tangent turns through 270°, so it is parallel to any fixed w somewhere.
- **Label.** y = 0.8x₁ − 0.6x₂ + 0.3 + 0.25 sin(3θ), sampled at N = 48 points uniform in arc length (seed 0).
- **Probe.** ŷ(x) = wᵀx + b, fitted by plain gradient descent on the OLS loss (1/N) Σ (y_i − wᵀx_i − b)² from
  w₀ = (−0.5, 0.9), b₀ = 0. After 300 steps it equals the closed-form OLS fit. OLS squares the vertical gaps in y at
  fixed x, not a distance from the data to a surface.
- **Flat in R².** The probe's level sets wᵀx + b = c are parallel straight lines, w is their normal, and its Hessian in
  R² is zero.
- **The split.** At each point p of M, w = w_T + w_N with w_T along the unit tangent T and w_N along the normal N.
  w is fixed; the split changes because T and N turn with M.
- **Why ⟨w_N, II⟩.** After arc length h, M has left its tangent line by gap = x(s + h) − x(s) − hT ≈ ½ II(T, T) h²,
  with II(T, T) = d²x/ds² = κN. The probe reads the gap through w, and only w_N sees it, so
  d²ŷ/ds² = K = ⟨w_N, II(T, T)⟩. On the unit circle this is K = −(w·x).
- **The comparison.** The label's second derivative along M is H = Hess_M y = d²y/ds². K is linear in w, so the two
  numbers of w fix the whole curve K(s); it cannot follow H everywhere. The red fill is H − K.
- **Codimension.** In R² the normal space is a line, so w_N = (w·N)N and K = (w·N)κ. In the paper's setting
  (R^768 for ViT-B) the normal space has many directions and II(u, v) is a vector in it; the split and ⟨w_N, II⟩ are
  the same.

### Stages

1. M is drawn, with the label y along M on the right.
2. Gradient descent fits w and b. The green level lines turn with w, the green ŷ curve moves onto the orange y, and
   the red bars are the vertical residuals.
3. A point p walks along M carrying the fixed w and its split into w_T (grey) and w_N (purple). The lower right panel
   traces K = ⟨w_N, II⟩. Where M runs along a level line w is all normal, so K = ±|w|κ; where M runs along w,
   w_N = 0 and K = 0.
4. At the p where |K| is largest, the left panel zooms in and two walks of the same length h start from p: one
   along M (blue band), ending at x(s + h), and one straight along the tangent line (solid grey), ending at p + hT.
   The red segment joins the two ends: the gap ≈ ½ II(T, T) h², pointing along N. Along the tangent the probe
   changes linearly; along M it also picks up w·gap. Upper right: ŷ along M minus the tangent walk's ŷ, against
   ½ K_p h² (dashed). The readout prints w·gap and ½ K_p h².
5. The label's H (orange) joins K, with the gap H − K filled red, and p walks along M once more.

Controls are those of the first animation; the checkboxes show or hide the level lines, the w split, the residuals
and the mismatch fill.

### Running it

```bash
uv run tools/animation/probe_normal_split_animation.py --skip-video   # HTML only
uv run tools/animation/probe_normal_split_animation.py                # HTML and MP4, about 3 minutes
```

### Checks

```bash
uv run --no-project --with numpy==2.5.1 --with pytest==9.1.1 python -m pytest -q tests/tools/test_probe_normal_split_animation.py
```

The tests run in under a second and need numpy only. They check:

- K = ⟨w_N, II(T, T)⟩ and H against second derivatives in arc length taken by finite differences of the embedding
  alone, at five points.
- On the unit circle, K = −(w·x).
- That w_T + w_N = w with w_T ⟂ w_N, that II is normal to M, and that a w tangent to M gives K = 0.
- That the gap is ½ II h² and the probe reads ½ K h², both to third order in h.
- That gradient descent reaches the closed-form OLS fit without the loss rising.

## The probe read along M in 3-D: sheet, wall and w_N

The fourth animation takes the curve M, label and OLS probe of the third and adds the probe's output ŷ as a vertical
axis, to show what "ŷ evaluated only on M" looks like, where w_N lives and what II looks like.

| File | What it is |
|---|---|
| `probe_sheet_wall_animation.html` | the interactive animation (plotly.js inlined, works offline) |
| `probe_sheet_wall_animation.mp4` | the same 160 frames as a video, 1280×760 |
| `probe_sheet_wall_animation.py` | the source; it imports the third script's math |
| `tests/tools/test_probe_sheet_wall_animation.py` | checks of the geometry (below) |

### Stages

1. **The floor.** The input plane (x₁, x₂) with M and the probe's level lines wᵀx + b = c, 0.5 apart in ŷ. The
   vertical axis is the probe's output, not an input direction.
2. **Picture 1: a flat sheet.** Every floor point x is lifted to height ŷ(x): the probe's graph is a flat tilted sheet.
   ŷ evaluated only on M is the part of the sheet directly above M (grey lines go straight up from M), a 1-D curve in
   3-D. The sheet is flat; the curve is not straight.
3. **Picture 2: a bent wall.** A vertical wall stands on M, and the flat sheet cuts it in the same curve. The label y on
   M (orange) lies on the wall too, but on no flat sheet, since no linear readout reaches its extra wiggle. A straight
   wall (M straight) would give a straight cut.
4. **Where w_N lives.** A point p walks along M. w, w_T and w_N are drawn in the floor: they are directions in the
   input space, and w_N is the part of w that points off M within the floor. The dashed arrow above p is the sheet's
   normal (−w, 1)/|(−w, 1)|. It points up into the output axis and is not w_N. Purple ticks along M show w_N, scaled.
5. **What II looks like.** The sheet and wall fade and the camera looks down at the floor. At p, II(T, T) = d²x/ds²
   (red) is a vector in the floor: it points toward the side M curves to, and its length is the curvature κ, 1 / the
   radius of the circle that best fits M at p (dotted). Red ticks along M show II everywhere: long where M bends
   sharply, short where it is nearly straight. II and w_N both lie on the normal line through p, so
   K = ⟨w_N, II⟩ = (w·N)κ, positive when they point the same way and negative when opposite. The readout gives κ, the
   radius, w·N and K as p walks along M.
6. **Unroll the wall.** The wall's foot straightens into an axis of arc length s (squeezed to fit the floor, order
   kept), and the two curves become ŷ(s) and y(s), the third animation's upper right panel. The green curve's bend came
   from M; its size is K = ⟨w_N, II⟩.

The unrolling is drawn as a straight blend from M to a line, which is exact at both ends but not length-preserving in
between. The checkboxes show or hide the probe sheet, the wall, the level lines, the sheet's normal and II.

### Running it

```bash
uv run tools/animation/probe_sheet_wall_animation.py --skip-video   # HTML only
uv run tools/animation/probe_sheet_wall_animation.py                # HTML and MP4, several minutes
```

### Checks

```bash
uv run --no-project --with numpy==2.5.1 --with pytest==9.1.1 python -m pytest -q tests/tools/test_probe_sheet_wall_animation.py
```

They check that the sheet's normal is perpendicular to the sheet and has a component along the output axis (unlike
w_N, which lies in the floor), that the unrolled wall starts on M and ends on a straight line with arc length in order,
that the wall's two curves are the probe and the label on M, and that the best-fitting circle passes through p, is
tangent to M there, has radius 1/|II| and stays within O(h³) of M nearby.

## Two kinds of simple label: a static figure

`two_simple_labels_figure.{py,html,png,pdf}` is a five-panel figure on the same ellipse arc M as the 2-D animation,
for answering "isn't the mismatch just least squares?". It compares two labels that are simple in different senses:

- **A, linear in the embedding:** y = 0.6x₁ − 0.5x₂ + 0.2. Its curvature along M is H = ⟨β_N, II⟩.
- **B, linear along M:** y = 2s/S − 1, s the arc length. Its curvature along M is H = 0.

| panel | what it shows |
|---|---|
| (a) | M, label B's OLS probe as level lines, and its w |
| (b) | both labels and their OLS fits along M (A is fitted exactly) |
| (c) | H and K = ⟨w_N, II⟩ along M: for A they coincide; for B, H = 0 and K is not, the mismatch shaded |
| (d) | the mismatch RMS against sample size N (label noise σ = 0.05, 60 draws, median and quartiles): A falls to zero, it is estimation error; B settles at 0.364, its value with infinite data |
| (e) | the best trade-off any linear readout has between fitting values and fitting curvature (minimising value error + λ · curvature mismatch over λ): A reaches (0, 0); for B, OLS sits at one end and w = 0 (no bending, no fit) at the other, and no w is closer than 0.35 to the origin |

On this M no nonzero w is free of curvature: the smallest RMS of ⟨w_N, II⟩ over unit w is 0.476. For a label that is
simple along M, the mismatch is the bending a flat readout forces onto it, and neither more data nor a different linear
readout removes it. Whether real labels are closer to A or to B is an empirical question this toy does not answer.

```bash
uv run tools/animation/two_simple_labels_figure.py      # HTML, PNG and PDF next to the script, about a minute
uv run --no-project --with numpy==2.5.1 --with pytest==9.1.1 python -m pytest -q tests/tools/test_two_simple_labels_figure.py
```

The tests check that B has zero Hessian along M, that A's mismatch vanishes with infinite data and B's does not, that
more data shrinks A's mismatch tenfold while B's settles at its infinite-data value, that no nonzero w is curvature-free
on M, and that some linear readout fits A's values and curvature exactly while every one misses B's by at least 0.05.
