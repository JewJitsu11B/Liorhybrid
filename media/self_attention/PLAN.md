# Plan: self-attention, visualized and lifted

Status: plan only. Nothing here is built yet.

## Goal

One narrated, captioned video, in six chapters, that:

1. shows standard self-attention exactly as it computes, step by step;
2. places LLM attention, JEPA and SSMs on one map, then Clifford, geometric and Lorentz-equivariant
   networks on the same map;
3. shows the lift of the field-theoretic paper: the causal past instead of a mask, transport instead
   of positional encoding, the whole product instead of its scalar part, and the closure JJ† as the
   forced nonlinearity;
4. makes the case for stateful non-abelian holonomic memory through Sylvester's law of inertia,
   light cones and causal curvature.

Spine of the argument, from the paper: *dot-product attention is the scalar part of the product,
read by one fixed observer, transported flatly along a line, mixed with real weights.* Each chapter
removes one of those restrictions. Deep-dive videos on single chapters can follow later.

## Tooling

- **Manim.** Grant Sanderson's public library, MIT licensed. Use Manim Community Edition (Cairo
  renderer) for headless rendering in this container. ManimGL, his own fork, needs OpenGL and is
  harder to run headless; keep it optional.
  - Install: `pip install manim`. It also needs a LaTeX distribution (`texlive-latex-extra`,
    `dvisvgm`) through apt, plus ffmpeg, which is already present.
- **His public video code** (`3b1b/videos`, which has the 2024 transformer and attention chapters) is
  a reference for technique only. Write original scenes and do not copy his assets or scene code.
  Check that repository's license before reusing any of it.
- **Pipeline carried over from the exceptional-chain video:**
  - Piper neural narration, one clip per sentence;
  - captions burned in, in a band below the picture;
  - the SRT file kept beside the video.
- **New in this pipeline:** each visual cue is keyed to its sentence, so picture and voice stay
  locked. The O → G2 → F4 video only aligned them roughly.
- **Standard checks apply to everything:**
  - scene code passes mypy and pyright;
  - tensor code is runtime-checked with jaxtyping and beartype;
  - every identity shown on screen has a SymPy check;
  - every claim tagged with a Lean theorem names that theorem from `canonicalization/lean`.

Layout:

```
media/self_attention/
  PLAN.md
  scenes/          manim scenes, one file per chapter
  checks/          sympy checks for every on-screen identity (run by scripts/check.py)
  narration/       the script, spoken and caption forms, by chapter
  render.py        narration -> sentence-locked cues -> manim -> mux -> captions
```

## Chapters

### Chapter 1. Attention as it computes

- Tokens become vectors. Then queries, keys and values: q = x W_Q, k = x W_K, v = x W_V (row vectors; scores Q Kᵀ).
- The score matrix QKᵀ/√d as a heat map; the causal mask j ≤ i as a triangle; softmax row by row;
  the weighted sum of values.
- The KV cache growing token by token: the memory is a list, not a state.
- RoPE as a rotation of each 2D slice of q and k by an angle proportional to position. Show that
  ⟨R_i q, R_j k⟩ = ⟨q, R_{j−i} k⟩, so only the offset j − i survives.
- Check: a SymPy check of the RoPE identity, plus a small jaxtyping-annotated NumPy or PyTorch
  attention whose outputs are drawn directly in the scenes.

### Chapter 2. The map of architectures

One diagram, each family placed by four questions:

1. What is the memory: a growing list, or a fixed state?
2. What carries the past to the present: a mask, a recurrence or a transport?
3. What is the score: scalar, multivector, or an invariant form with a signature?
4. Do transitions commute, giving abelian holonomy, or not, giving non-abelian holonomy?

| Family | Memory | Transport | Score | Transitions |
|---|---|---|---|---|
| Transformer LLM | KV list, grows with context | causal mask + RoPE (flat, abelian, on a line) | ⟨q,k⟩, scalar | trivial holonomy |
| JEPA (I-JEPA, V-JEPA) | none; context to target in latent space | predictor network | energy or distance in embedding space | n/a; prediction is non-generative, in representation space |
| SSM: S4, Mamba | fixed state h | h_t = A_t h_{t−1} + B_t x_t | readout C h | diagonal A_t: they commute, so abelian |
| DeltaNet, RWKV-7 | fixed matrix state | generalized Householder updates | readout | non-commuting, so non-abelian |
| Clifford NNs (CNN layers, CGENN) | per layer | none | geometric product, multivector | equivariant, static |
| GATr / L-GATr | per layer | none | invariant inner product of G(3,0,1), or Minkowski for L-GATr | equivariant, static |
| LorentzNet, Lorentz-group NNs | per layer | none | Minkowski product, signature (1,3) | equivariant, static |
| Gauge-equivariant CNNs | per layer | parallel transport on a mesh | feature fields | transport on a fixed geometry |
| CAL lift (the paper) | carrier J(x′) over the causal past J⁻(x) | P(x, x′) in SL(2,C) or U(2), path-ordered | closure JJ†: Born (tr), Lorentz (det), Killing (κ) | non-abelian; curvature and Aharonov–Bohm holonomy |

Points to make honestly:

- **The non-abelian rows already exist in ML.** Merrill, Petty and Sabharwal (2024) show diagonal
  SSMs cannot track the state of non-solvable groups. Grazzi et al. (2024) show that non-commuting
  transitions with negative eigenvalues can, for example S5. The lift's claim is therefore not that
  non-abelian memory is new. Its difference is:
  - **the structure group:** SL(2,C), with an invariant indefinite form;
  - **the domain:** the causal past instead of a line;
  - **the readouts:** forced, not chosen.
- **Lorentz-equivariant nets already score with an indefinite form.** Their signature is built in,
  but they are static. They have no memory kernel over a causal past and no holonomy-carrying
  transport.
- **JEPA differs on what is predicted,** a representation rather than a token. It is not a different
  memory mechanism, so it sits on a separate axis of the map.

### Chapter 3. What the dot product throws away

This chapter follows the paper's five restrictions, one scene each:

1. **Transpose versus adjoint.** Over C, tr(JJᵀ) can vanish on a nonzero J, while tr(JJ†) is
   zero only at J = 0. The transpose splits into † for the closure (Born) and adj for the form
   (Lorentz).
2. **The rest of the product.** The lift sends Q to J and Kᵀ to J†, so QKᵀ goes to the closure JJ†: four real components, and the score keeps 1 (Re tr JJ†). The wedge a ∧ b,
   the plane of the pair, is dropped: every key rotated about q scores the same.
3. **Normalization.** Cosine attention divides out ℝ>0 and forgets the Born weight; plain 1/√d
   scaling keeps it.
4. **Signature.** A positive-definite score has no null cone, so causality has to be imposed by a
   mask instead of read from the form.
5. **Phase and interference.** Softmax weights add as probabilities, so the cross term
   2 Re e^{−iΔ} tr J₁J₂† of two paths cannot occur.

Visual: the closure JJ† drawn as its four real components, its scalar part lit and everything else greyed out.
- Lean tags: the theorem names in the paper's lift section, such as
  `trace_mul_transpose_not_definite`, `eps_transpose_eq_adjugate` and `born_two_paths`.

### Chapter 4. Sylvester's law of inertia and the light cone

- **The law.** Under congruence X ↦ G X G†, a Hermitian form keeps the number of positive, negative
  and zero eigenvalues.
  - det on Herm(2) has signature (1,3).
  - Its null cone consists of the pure states, ∂H³: the light cone.
  - Boosts change the Born readout but cannot change the signature. That is why the causal structure
    is frame-independent and can be read from the form.
  - The real Killing form has signature (3,3): rotations negative, boosts positive.
- **Physics check to include on screen.** In standard attention the bilinear form on inputs,
  B = W_Q W_Kᵀ, is not positive definite in general. Its symmetric part can have any signature, and
  by Sylvester's law that signature is basis-independent. But it is learned, unconstrained, not tied
  to any causal order, and not preserved by any symmetry of the data. Only the head-space product
  ⟨q,k⟩ is Euclidean. The accurate contrast is therefore not "attention is positive definite". It
  is: attention's signature is an accident of training, while the carrier's signature is fixed by
  the algebra and invariant under SL(2,C).
- **Visual.**
  - The Hermitian slice as Minkowski space, with the cone drawn.
  - A boost sweeping points along hyperboloids: the Born value changes and the cone stays put.
  - A side panel shows a random W_Q W_Kᵀ with its eigenvalue signs counted, and how those signs
    change from seed to seed.
- **Checks.**
  - SymPy: invariance of the signature under random G ∈ SL(2,C).
  - SymPy: det X = (tr X)²/4 + κ(iX, iX)/8.
  - Lean: `cat_killingForm_real_signature_all`.

### Chapter 5. Transport, curvature and holonomy: the memory

- **RoPE as transport.** It is a flat abelian connection on a line. The line is simply connected,
  so every loop has trivial holonomy and only j − i survives.
- **The lift.** The past is J⁻(x), a causal poset, not a line. A carrier J(x′) is carried to x by
  P(x, x′).
  - Two routes from x′ to x can differ.
  - Around a contractible loop the difference is curvature: 1 + ½ i F_{μν} δσ^{μν}.
  - Around a non-contractible loop it is Aharonov–Bohm: F = 0 on every path, and a phase anyway.
- **Non-abelian means order matters.** P(γ₂)P(γ₁) ≠ P(γ₁)P(γ₂). The memory then records the order
  of events intrinsically, not through an index.
  - Visual: the same set of past events transported along two causal orderings, arriving with
    different carriers.
  - Contrast with Mamba's diagonal, commuting transitions, where the order of products is invisible.
- **Stateful.** The closure JJ† re-enters the law as the context-dependent current, so the state is
  the accumulated, transported closure, not a cache of tokens.
- **Visual.**
  - A flux tube with the two-path fringe 4cos²(Φ/2): the paper's B.5/B.6 worked example.
  - Then an SU(2) loop on the sphere, where the holonomy rotates the carrier.
- **Checks.** Lean: `flux_tube_holonomy`, `born_two_paths`, `relative_phase`, `cat_hol_iso_iff`. The
  non-abelian path ordering gets a new SymPy check. The paper notes this is cited, not
  machine-checked (§B.7, Ambrose–Singer).

### Chapter 6. The forced nonlinearity, and the summary

- Softmax is chosen. The closure is forced: no equivariant linear map M2(C) → Herm(2) exists, and
  exactly one quadratic one does.
- The CHSH aside: real convex scores are bounded by 2, while the joint closure of two carriers reaches
  2√2 (`chsh_local`, `chsh_tsirelson_attained`). Optional; include it only if it fits.
- End on the paper's one-line summary, with each of the five restrictions struck through as it is
  lifted.

## Physics and math guardrails

- RoPE as a flat abelian connection on a line, and trivial holonomy for simply connected position
  spaces: state these as the paper does.
- Curvature as holonomy around contractible loops (Stokes, Ambrose–Singer): cite it, and do not
  present it as machine-checked.
- Sylvester's law concerns congruence, X ↦ G X G†, not similarity. Say so on screen, because the
  two are often confused.
- SSM claims: Mamba's transition matrices are diagonal, hence commuting. DeltaNet and RWKV-7 are
  not. Cite Merrill et al. 2024 and Grazzi et al. 2024 for the state-tracking results.
- JEPA: predicts in representation space, with an EMA target encoder or regularization to prevent
  collapse. Cite LeCun 2022, Assran et al. 2023 (I-JEPA) and Bardes et al. 2024 (V-JEPA).
- Clifford and Lorentz: Brandstetter et al. 2022 (Clifford layers), Ruhe et al. 2023 (CGENN),
  Brehmer et al. 2023 (GATr), Spinner et al. 2024 (L-GATr), Gong et al. 2022 (LorentzNet),
  Bogatskiy et al. 2020, Cohen et al. 2019 (gauge-equivariant CNNs), Zhdanov et al. 2024
  (Clifford-steerable CNNs on Minkowski space).

## Build order

1. Install Manim CE and LaTeX; render one test scene headless; extend the setup script.
2. Narration and caption pipeline with sentence-locked cues, ported from `render_chain.py`.
3. Chapter 1, the baseline everyone knows, end to end. Review it before building the rest.
4. Chapters 4 and 5, the core argument.
5. Chapters 2, 3 and 6, then assemble the single video.
6. SymPy checks per chapter, wired into `scripts/check.py`.

## Open decisions

- Decided: one video in six chapters. Deep dives on single chapters come later as separate videos.
- Audience: ML engineers, physicists, or both? This sets how much of chapter 1 to keep.
- Whether to include the CHSH aside.
