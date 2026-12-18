# Imaging fidelity: plan for a second outside domain

*DRAFT, pending audits and checks. 17 December 2026, revision 3: tolerance stacking; tangent structure, path functors and holonomy; Sam's placement decision. Placement decided by Sam (option A, 17 December 2026); decisions 2 to 6 open.*

## Why

**The precedent.** Sam's own CAL papers have shaped the plan twice:
- as the papers' self-test, which runs every release and records failures without blocking;
- as the four benchmark papers, the graduation test for v0.2.

Both give the project an outside body of claims that it must handle and cannot tune itself to.

**The new input.** A reviewer working on a pathology imaging core described a second such body of claims. On 17 December the reviewer gave three requirements:
1. image fidelity must be kept through format conversions and transformations;
2. presentation must stay fast in a browser;
3. the core is walled off from clinical data, apart from a small anonymized subset.

**Why it suits the project.** These are exact, mechanical claims (pixels, tiles, coordinates, error budgets). They suit Custodiet better than the diagnosis-model framing of the first summary did. They also add what the CAL corpus lacks: claims about large data, produced by third-party code (decoders, encoders), with a real fidelity and performance trade-off. Errors in such a pipeline also **stack**: each stage adds error, and each later stage can amplify the error it receives.

## What the domain adds to the project

| Gap in the current plan | What imaging supplies |
| --- | --- |
| Every family certifies small objects; nothing exercises the case where the kernel cannot hold the data. | Gigapixel slides force an explicit split. Bulk claims are checked by two independent programs; small exact parts are checked by the kernel; the record says which route checked what. |
| Independent routes are assumed to agree exactly. | Lossy JPEG decoders are not bit-exact. Claims have to carry either a pinned decoder or a stated tolerance. This is a general lesson for any family that depends on third-party numerics. |
| No family certifies a chain. Every certificate is about one step. | Tolerance stacking: a certified end-to-end bound built from per-stage bounds, with a budget split across stages by linear programming. |
| The decision rule (accept, reject or abstain) has been illustrated on toy data. | Two practical uses. On the quality and error curve, abstain means "measure this setting". On a stacked bound, abstain means "the bound is too loose to decide; tighten it". |
| F4 moderation (step 6) has no applied corpus. | Per scanner or per source format strata give it one. |
| Testability kind S (simulated data with a known generating process) is thin. | Synthetic slides are kind S by construction. |

## Tolerance stacking

### The problem

A slide reaches the browser through a chain of stages:

1. decode the vendor format;
2. apply the colour transform;
3. resample or register;
4. quantize to 8 bits;
5. build the pyramid;
6. re-encode the tiles for the browser;
7. decode the tiles in the viewer.

Each stage may be within its own tolerance while the chain as a whole is not. Each stage adds its own error, and a later stage can amplify an earlier error: a sharpening filter or a colour matrix with entries above 1 enlarges what it receives. Usually nobody owns the end-to-end number.

### The bound that can be certified

Each stage i is described by two numbers:
- **e(i):** its own error against the ideal stage. This is either measured exactly on the data, or declared as a stage property (decoder tolerance plus or minus 1, rounding to integers 1/2, and so on).
- **L(i):** its amplification factor, in the maximum-per-pixel norm. For a linear filter or colour matrix, this is the largest absolute row sum. It is an exact fraction when the coefficients are fractions. Clamping and rounding have factor 1.

For any input, the end-to-end error then satisfies

  **E <= e(1) L(2) L(3) ... L(n) + e(2) L(3) ... L(n) + ... + e(n),**

where each stage's own error is multiplied by the amplification of every stage after it.

**Status of the pieces.** This is the standard worst-case propagation bound. It needs no assumption about how errors combine. It would be proved once in Lean for vectors of any finite size (step I10a); the kernel then checks each instance on exact fractions, and the Python re-check recomputes it independently.

**What is labelled, not certified.** The usual engineering shortcut, root-sum-square ("add the errors in quadrature"), assumes independent random errors. It can be reported, but only as an estimate under a stated assumption, never as a certificate. The F4 moderation family already draws the same line in its scope text: sharp only under independence.

### Deciding with a bound that may be loose

The worst-case sum can overstate the real error, because errors partly cancel. That looseness is a reason to apply the three-valued decision rule:
- **L:** the largest end-to-end error actually measured on the fixture slides, checked exactly. Any real input can do at least this badly, so it is a valid lower bound on the worst case.
- **U:** the certified stacked bound.
- **Verdict against the end-to-end budget t:**
  - **pass** if U < t: the chain is within budget for every input;
  - **fail** if L > t: a fixture already breaks the budget, and it is named;
  - **abstain** otherwise, with the gap U - L reported, together with the stage whose term in the sum is largest.

  Abstain points at the stage to work on: a tighter amplification factor, or a direct end-to-end measurement on more fixtures.

### Splitting the budget across stages

**As a linear program.** Given an end-to-end budget T, choosing the per-stage allowances e(i) is a linear program:
- maximize a stated benefit (for example, bytes saved, linear in the allowance over the measured range);
- subject to the stacked bound being at most T, and each e(i) lying between its floor and its ceiling.

The floors are the fixed costs: decoder tolerance, the 1/2 of 8-bit rounding.

**Certified by F1.** The released F1 family certifies the result:
- **Optimal:** the allowances, with dual prices. Each dual price is the marginal value of one more unit of budget at that stage, which shows where fidelity is cheapest to buy.
- **Infeasible:** a Farkas witness that the fixed floors alone already exceed T. The minimal-infeasibility step of v0.1.8.1 (step 10) then names the smallest set of stages that cannot all be met.

### Design rules that remove stacking, and their checks

| Rule | Check | Planted fault |
| --- | --- | --- |
| **Compose exactly, round once.** Geometric transforms are composed as exact rational matrices, and pixel positions are rounded once at the end. | The certificate declares the rounding points; the composite is compared exactly. | Rounding after each of three transforms (drift of up to three half-pixels). |
| **Derive each pyramid level from level 0, or bound the chain.** A level built from the level below inherits that level's resampling and re-encoding error. | The certificate states which. A chained pyramid must carry its stacked bound per level. | Level 5 built from a re-encoded level 4, with no bound declared. |
| **One lossy encode per path.** Re-encoding lossy data adds generation loss. | Lossy stages are counted along each path; a second one needs a declared budget. | A JPEG re-encoded to JPEG. |
| **Amplifying stages declare their factor.** | L(i) is recomputed exactly from the coefficients. | A sharpening filter declared with factor 1. |

## Tangent structure, path functors and holonomy

Sam asked on 17 December how tangent categories, path functors and holonomy apply. Each one gives the pipeline a structure that the stacking bound and the round-trip tests only touch.

### Tangent structure: error propagation composes

In a tangent category (Rosický; Cockett and Cruttwell), each map f has a tangent map Tf, and composition respects it: T(g after f) = Tg after Tf. That is the chain rule. For a pipeline, the tangent map of a stage is its linearization, and it carries a small input error to an output error. Two consequences follow.

1. **Why the stacking bound is sound.** The amplification factor L(i) is a bound on the norm of stage i's tangent map, taken over the whole input range. That range-wide bound is what turns the derivative into a Lipschitz constant. Because tangent maps compose, the per-stage factors multiply.
2. **A tighter bound: compose first, then take the norm.** For linear stages, multiplying the stage matrices exactly and then taking the norm of the product is never worse than the product of the norms, and is often much better. A sharpening filter followed by a smoothing one nearly cancels, and the product of norms misses that. This is the same rule as "compose exactly, round once", applied to errors instead of coordinates. Nonlinear stages (gamma and tone curves, colour-space conversions) are bounded over their domain with exact interval arithmetic. Rounding and quantization have no derivative; they enter as additive terms e(i).

**Recommendation.** Use tangent categories as the design language, and implement with Mathlib's Lipschitz composition (`LipschitzWith.comp`) and derivative chain rule. Mathlib has no tangent-category library, and the computation does not need one.

### Path functors: a pipeline is a path

Formats and representations are the objects: vendor file, pyramidal TIFF, DICOM whole-slide image, browser tiles, a colour space, a coordinate frame. Conversions and transforms are the arrows. A pipeline is a path, and a **path functor** sends each path to what it does: its composite transform together with its error bound. Being a functor means the meaning of a long path is assembled from its steps, never measured anew. This is the formal home of both the stacking bound and the coordinate maps. The same idea appears in CAL as transport along histories, so the two corpora share one vocabulary.

### Holonomy: what a loop does

Two paths with the same ends (vendor to browser tiles directly, or by way of DICOM) form a loop, and so does any round trip. The **holonomy** of the loop is the result of going around it.
- **Trivial holonomy:** the identity, up to the certified bound. The two routes agree, and the system is flat.
- **Nontrivial holonomy:** a named loop together with the element it produces. Examples: a translation of 1.5 pixels; a rotation of 0.01 radian between registrations; a colour shift after a trip from sRGB to Lab and back.

**Where this is a real problem.** Serial sections stained differently (H&E, then immunohistochemistry) are registered pairwise. Around three sections, the pairwise registrations often fail to compose to the identity. Today that inconsistency is found by eye, if at all.

**What already exists.**
- The released gluing certificate (Čech degree 1) settles the case where offsets add (translations): either a global alignment exists, or a loop is named whose offsets cannot close.
- The gauge-group work (S3, SU(2), SU(3)) and the planned v0.1.9 certificates for holonomy along histories handle the case where the order of composition matters.

**What imaging adds.** Affine transforms with exact rational entries, where the order of composition matters and the holonomy of each loop is a product of matrices, computed exactly. Colour loops are nonlinear, so their holonomy is certified only up to the stacked bound around the loop.

**The decision rule applies to loops too.** For each loop:
- the lower bound is the round-trip error actually measured on the fixtures;
- the upper bound is the certified bound around the loop;
- the loop is flat if the upper bound is under budget, and named and refused if the lower bound is over it; otherwise the verdict abstains.

### Pros, cons and alternatives

| Approach | Pros | Cons |
| --- | --- | --- |
| **Compose first, then take the norm (I10e)** | Tighter bounds; fewer abstentions; exact for linear stages | Needs each linear stage's matrix or kernel, not just a factor |
| **Holonomy certificates on the conversion and registration graph (I11)** | Catches what pairwise checks cannot: inconsistent registrations and routes that disagree. Reuses the gluing and gauge machinery, and gives the v0.1.9 holonomy certificates an applied corpus | One certificate per independent loop; colour loops are bounded, not exact |
| Alternative: round-trip tests only (I5) | Already planned; simple | One loop at a time; no global statement; no named obstruction |
| Alternative: a full tangent-category library in Lean | The most general | Large cost; nothing here needs more than Lipschitz composition |

**Recommendation:** add I10e and I11, and use tangent categories as the design language.

## Options for where it goes

| Option | Pros | Cons |
| --- | --- | --- |
| **A. Foundations now, as a side track outside the v0.1.8.1 steps; the family in v0.1.9.** | No effect on the catch-up critical path (3, 12, 14, 18, 19). The independent pieces start while wave 2 waits. The family lands next to the semiotics corpora, which are also "corpora on shipped families". | v0.1.9 grows. The side track competes for the memory pool, but its jobs are light and can run at low priority. |
| B. Add it to v0.1.8.1 as steps 20 onward. | Ships soonest. | It contradicts the purpose of "Operation Catch Up". It lengthens the release and risks repeating the v0.1.7 slip. |
| C. Defer it all to after v0.2. | No scope change at all. | Loses the outside requirement while it is fresh. Paper review in v0.2 would also benefit from the large-data split being settled first. |
| D. Only a corpus on existing families (gluing, rank, Kan bounds, LP), with no new family. | Cheapest; mostly fixtures. The budget split could even ship this way, on F1 alone. | Leaves out the central claims (pixel equality, error budgets, pyramids, tile grids) and the stacking theorem. |

**Decided (Sam, 17 December 2026): option A.**

## Steps

These are numbered I1 to I11 so they do not collide with the v0.1.8.1 steps.

| Step | What | Depends on | Size |
| --- | --- | --- | --- |
| I1 | Requirements note: the reviewer's three requirements, each turned into claim kinds, plus a scope statement of what is not claimed (browser speed, floating-point processing, provenance). The pipeline is modelled as a list of stages, each declaring its own error and amplification factor. | none | small |
| I2 | Decoder environment: a separate venv (never `~/.venvs/custodes` or `~/miniforge3`). It holds two decoding stacks that share no decoding code, for example tifffile with imagecodecs on one side and OpenSlide with libvips on the other, plus pydicom for DICOM whole-slide. Versions are pinned and hash-locked as in G7. Decided 2026-12-17 (Sam: "Add decoder libraries to library of Alexandria part except enough to test basic functionality"): the full set (imagecodecs, OpenSlide with libvips, pydicom) goes to the Library of Alexandria (v0.1.10); v0.1.9 ships the minimal set, tifffile and Pillow in `~/.venvs/imaging`, hash-locked (built 2026-12-18; both readers agree on a 16-bit reference tile). With one lossy decoder, every lossy claim carries a stated tolerance until the full set arrives. | decided | small |
| I3 | Synthetic-slide generator (kind S): checkerboards, single-pixel lines, 16-bit ramps, colour charts, awkward edge tiles, multi-level pyramids. Each slide has its known answer written beside it, including known worst-case inputs for each stage, for example a checkerboard for a sharpening filter. | none | small |
| I4 | Decoder study: how often and by how much the two stacks disagree on lossy tiles. The result fixes, per codec, either a pinned decoder or a stated tolerance, and that tolerance becomes the decode stage's e(i). | I2, I3 | small |
| I5 | Exact checkers in Python, sharing no code with any producer: pixel equality, exact error sums, recomputation of each pyramid level, partition of the tile grid, exact rational level factors and coordinate maps. Every stage check also emits its e(i) and L(i). Each check comes with planted faults and a sabotage. | I3, I4 | medium |
| I6 | Kernel side in Lean: the tile-grid partition, the coordinate maps, the error-budget verdict and small-tile equality, each with a soundness theorem. Gigapixel checks stay in I5 by design, and the G8 scope text says so. | I5 | medium |
| I7 | Decision layer, using existing machinery: Kan bounds with the monotone rule on quality and error; F4 moderation per scanner or format; a dominance check over measured (error, bytes, decode time), with timings recorded as trusted measured inputs. | step 6 merged (F4); I5 | small |
| I8 | Corpus with sidecars, from synthetic slides only. Each `.meta.toml` records the decoder pins or tolerance and the stage list. | I5, I6, I10 | small |
| I9 | Real-scanner confirmation: a few slides from the reviewer's anonymized subset, run by the reviewer on the reviewer's own machine. Only certificates (numbers) come back. This pass is the family's graduation test, as the benchmark papers are for v0.2. | I8 and a pip release containing the family | small, outside |
| I10 | Tolerance stacking, in five parts. (a) A Lean theorem for the stacked bound on finite vectors in the maximum norm, with kernel-checked instances on fractions. (b) The four design-rule checks, each with its planted fault. (c) The pass, fail or abstain verdict, with L taken from measured fixtures and U from the stacked bound. (d) Budget split as an F1 linear program, with infeasibility handed to step 10's minimal-infeasibility check. (e) Compose first, then take the norm: exact products of linear stages, interval bounds for nonlinear ones. | I5 (stage numbers); I6 for (a); F1 for (d); v0.1.8.1 step 10 for the infeasibility naming | medium |
| I11 | Holonomy on the conversion and registration graph: list the independent loops; for each, either show its holonomy is the identity (exact for rational affine transforms; within the stacked bound for colour), or name the loop and its element. Translations reuse the released gluing certificate; noncommuting transforms reuse the gauge-group work of v0.1.9. Planted faults: three serial-section registrations that do not close; two conversion routes that disagree by one pixel; an sRGB to Lab round trip that drifts. | I5, I10; v0.1.9 holonomy certificates | medium |

**Sequencing.**
- **Now:** I1, I3 and (once approved) I2 can start in parallel with v0.1.8.1 wave 2. None of them touches a file that a v0.1.8.1 step touches.
- **Also now:** I10a, the Lean theorem, is pure mathematics with no data. It can start now on its own branch.
- **v0.1.9 family:** I4 to I8, I10b to I10e, and I11.
- **After release:** I9 waits for a release.
- **Critical path inside the family:** I3, I5, I10, I8, then I9.

## Gate and battery wiring (at family integration, as for every family)

- **G0:** planted cases for each check, including the four stacking faults above, plus a stacked bound computed with a too-small amplification factor. A sabotage of each check must be caught.
- **G4:** the claim statements are pinned.
- **G5:** the corruption suite runs on the certificates: a changed e(i), a changed L(i), a dropped stage, a swapped stage order.
- **G6:** the exact Python re-checks.
- **G7:** decoder pins.
- **G8:** the scope text states:
  - which route checked what (kernel or the two programs);
  - that root-sum-square figures are estimates, not certificates;
  - that browser timings are measured inputs.
- **Battery:** slide-scale checks run as their own step, record-only at first, like the papers' self-test (step 17's pattern). They become gating once their runtime and peak memory are measured over 5 runs.

## Preflight additions (built on step 1)

- **Disk:** estimated decoded size times 1.5, for both decoder stacks. A decoded slide can be 10 to 50 times its file size.
- **Memory grant:** the largest single tile batch times 1.25, taken from the memory-budget scheduler.
- **Pins:** decoder versions and hashes match the lock.
- **Data:** no fixture path outside the synthetic corpus, unless the run is an I9 run on the reviewer's machine. Refusal reason: "preflight: non-synthetic slide in repository run".

## Exit criteria for the family

1. Every claim kind has a genuine certificate accepted and at least one planted fault refused, for its named reason, by every route that applies.
2. The stacked-bound theorem is proved. `#print axioms` shows only propext, Classical.choice and Quot.sound.
3. On the synthetic corpus, the stacked bound is never below the measured end-to-end error. A violation is a soundness failure and blocks the family.
4. The budget split yields one certified optimal case and one certified infeasible case, the latter with its minimal set of stages named.
5. The reviewer's run (I9) returns certificates and records the outcome, whether pass, fail or abstain. Like the papers' self-test, a failure is recorded and does not block.

## Risks

| Risk | Effect | Mitigation |
| --- | --- | --- |
| The worst-case bound is too loose to be useful on real chains. | Most verdicts abstain. | Abstain names the dominant stage. Tighter amplification factors (for example, a norm per channel) are a later refinement, not a soundness change. |
| Vendor formats need proprietary decoders. | Only one independent route for that format. | The record shows the format as single-route, and G8 states it; the claim is weaker, not hidden. |
| Decoder libraries need system packages. | Installs without sudo may fail. | Wheels only. A format with no wheel is out of scope until it has one. |
| Slide-scale runs are heavy. | The memory pool fills up. | Budget scheduler at low priority; tile batches sized from measured peaks. |
| The outside reviewer's use changes. | Requirements drift. | I1 fixes the requirements for this family. New ones go to a later revision. |

## Rules carried over unchanged

- Heavy runs go through the memory-budget scheduler, after the preflight (step 1).
- Every check ships with planted faults and a sabotage it must catch.
- No clinical data in the repository, ever. Fixtures are synthetic; real-slide results are kept as numbers only.
- The repository names no outside person or employer. The plan refers to "an outside imaging-core reviewer".

## Decisions for Sam

1. Placement: decided, option A.
2. New dependencies for I2, in a separate venv: tifffile, imagecodecs, openslide-python (which needs the OpenSlide C library, available without sudo as a wheel), pyvips (which needs libvips) and pydicom. Alternative: a single stack only, which is cheaper but loses the independent route for decoding.
3. Whether the roadmap names the domain ("v0.1.9: semiotics corpora and an imaging-fidelity family") or keeps it as an unnamed second outside corpus.
4. Whether I1 to I3 and I10a start during v0.1.8.1 wave 2 or wait until v0.1.8.1 is released.
5. Stacking norm: maximum per pixel (recommended: simple, exact, matches "no pixel off by more than k"), or also a squared-error version. The squared-error version still composes in the worst case, but the bounds are looser and it doubles the Lean work.
6. Holonomy scope (I11): affine coordinates only at first (exact, recommended), or colour loops as well (bounded, needs I10e).
