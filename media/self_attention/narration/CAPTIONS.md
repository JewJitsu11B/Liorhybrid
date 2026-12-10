# Self-attention, visualized and lifted: closed-caption script

Draft narration in caption form, one line per caption cue, for one video in six chapters. The video is not built
yet (see `../PLAN.md`); timestamps will be filled in from the rendered SRT. Spoken forms (for
example "G two", "J dagger") will be derived from these lines the same way as in the
exceptional-chain video.

## Chapter 1. Attention as it computes

- A transformer reads text as a sequence of tokens, and each token becomes a vector.
- From each vector it makes three: a query, a key, and a value.
- Each of the three is the token's vector multiplied by its own learned matrix: one for queries, one for keys, and one for values.
- Each query is compared with every key by a dot product, scaled by one over the square root of the dimension.
- That gives a grid of scores: each row says how much one token attends to each of the others.
- In a language model a token may only look backward, so everything above the diagonal is masked out.
- Softmax turns each row into weights that are positive and sum to one.
- The output for each token is the weighted sum of the values.
- As the text grows, the keys and values are kept in a cache. The memory is a list that grows with the context.
- Position enters through rotary encoding: each two-dimensional slice of the query and the key is rotated by an angle proportional to its position.
- Rotations compose. Rotate the query by its position and the key by its position, and their dot product is the same as rotating only the key, by the difference of the two positions. Only that difference, the offset, survives.
- Keep that identity in mind. It is a statement about transport, and we will come back to it.

## Chapter 2. The map of architectures

- Put the architectures on one map, with four questions.
- What is the memory? What carries the past to the present? What is the score? And do the steps commute?
- A transformer: the memory is the cache, the past is carried by a mask and a rotation, the score is a scalar, and the rotations commute.
- JEPA predicts the representation of a hidden or future part from the visible part, in embedding space rather than in tokens.
- Its question is what to predict, not how to remember. It sits on a different axis of the map.
- State-space models such as S4 and Mamba keep a fixed-size state and update it at every step: h_t = A_t h_{t−1} + B_t x_t.
- In Mamba the transition matrices are diagonal, so they commute. The order in which they are multiplied cannot be seen in the product.
- That is a real limit: under standard complexity assumptions, diagonal state-space models cannot track the state of a non-solvable group such as S₅.
- Linear recurrences with non-commuting transitions, such as DeltaNet and RWKV-7, can. Order becomes part of the state.
- Clifford networks replace the dot product with the geometric product, and keep the whole multivector.
- The Geometric Algebra Transformer, and its Lorentz version, score with an invariant inner product that is built into the algebra.
- LorentzNet and Lorentz-group networks score with the Minkowski product, signature one, three.
- Gauge-equivariant networks carry features across a surface by parallel transport.
- Each of these keeps one part of the structure. None of them keeps all of it at once: a causal past, a non-abelian transport, an indefinite form, and readouts forced by the algebra.

## Chapter 3. What the dot product throws away

- Dot-product attention is the scalar part of a product, read by one fixed observer, transported flatly along a line, and mixed with real weights.
- Take the five restrictions one at a time.
- One: the transpose. Over the real numbers the transpose is the adjoint. Over the complex numbers they part.
- The trace of J Jᵀ can vanish on a nonzero J. The trace of J J† vanishes only at zero.
- So the transpose splits in two: the dagger for the closure, which is Born, and the adjugate for the form, which is Lorentz.
- Two: the rest of the product. The lift sends Q to J and Kᵀ to J†, so Q Kᵀ goes to the closure J J†: four real components. The score keeps one, the real part of the trace.
- For two vectors, ab = a · b + a ∧ b. The wedge, the plane of the pair and its sense of turning, is dropped.
- Every key rotated about the query scores the same.
- Three: normalization. Cosine attention divides out the scale and forgets the Born weight. Plain scaling by one over root d keeps it.
- Four: the signature. A positive-definite score has no null cone, so causality has to be imposed from outside, by a mask.
- Five: phase. Softmax weights add as probabilities, never as amplitudes, so the interference term between two paths cannot occur.

## Chapter 5. Sylvester's law and the light cone

- Sylvester's law of inertia: under a congruence, X ↦ G X G†, a Hermitian form keeps its numbers of positive, negative and zero directions.
- Congruence, not similarity. The two are easy to confuse, and only congruence preserves the signature this way.
- On two-by-two Hermitian matrices, the determinant is a form of signature one, three. It is the Minkowski interval.
- Its null cone is the set of pure states, the boundary of hyperbolic space. It is the light cone.
- A boost moves the points along hyperboloids. The Born reading, the trace, changes. The signature cannot.
- So the causal structure does not depend on the frame, and it can be read from the form itself.
- The real Killing form has signature three, three: rotations negative, boosts positive.
- And det X = (tr X)²/4 + κ(iX, iX)/8. Lorentz equals Born squared minus Killing.
- Now look at attention honestly. The form it applies to its inputs is the query matrix times the transpose of the key matrix.
- That form is not positive definite in general. Its symmetric part can have any signature, and by Sylvester's law that signature is the same in every basis.
- But it is learned. It changes from one training run to the next, and nothing ties it to the order of events.
- Here, the signature is fixed by the algebra and kept by the whole Lorentz group. The light cone is not a mask. It is part of the form.

## Chapter 6. Transport, curvature and holonomy: the memory

- Back to rotary encoding. Rotating by position is transport along a line, by a flat connection whose steps commute.
- A line has no loops that cannot be shrunk, and the connection has no curvature. Every loop returns unchanged.
- That is why only j − i survives. The route from j to i leaves no trace.
- In the lift, the past is not a line. It is the causal past of an event, J⁻(x), every event below x in the causal order.
- A carrier J(x′) at a past event is carried to x by a transport P(x, x′).
- Two routes from x′ to x can disagree.
- Around a small loop that can be shrunk, the disagreement is curvature: to first order, one plus one half i F times the enclosed area.
- Around a loop that cannot be shrunk, it can survive with no curvature at all. F is zero on every path, and a phase appears anyway. That is Aharonov–Bohm.
- Two paths around a flux tube interfere, and the fringe goes as four cos²(Φ/2).
- When the transport is non-abelian, order matters: P(γ₂) P(γ₁) is not P(γ₁) P(γ₂).
- The same past events, carried along two causal orderings, arrive as different carriers.
- So the memory records the order of events in the transport itself, not in an index.
- And it is stateful. The closure J J† re-enters the law as the current, so the state is the accumulated, transported closure, not a cache of tokens.

## Chapter 7. The forced nonlinearity

- In attention, the nonlinearity is softmax, and it is a choice.
- Here it is forced. No equivariant linear map takes the carrier to the Hermitian slice. Exactly one quadratic map does: the closure, J J†.
- From the closure come three readouts: Born by the trace, Lorentz by the determinant, Killing by the Lie bracket.
- Real convex scores obey the classical bound of two in the CHSH test. The joint closure of two carriers reaches two root two.
- So, once more: dot-product attention is the scalar part of a product, read by one fixed observer, transported flatly along a line, and mixed with real weights.
- Lift each restriction, and what is left is a field: a causal past, a curved non-abelian transport, an indefinite form with a light cone, and readouts the algebra forces.

## Pronunciation (the voice reads IPA)

The voice reads dictionary IPA (General American), not spellings. The full per-sentence IPA script for each chapter is in `narration/ipa/<Chapter>.md`; the lexicon is in `media/ipa_tts.py`.

| Written | IPA / spoken form |
|---|---|
| Fano | /fˈɑːnoʊ/ |
| spinor, spinors | /spˈaɪnɚ/, /spˈaɪnɚz/ |
| Lorentz | /lˈɔːɹɛnts/ |
| Minkowski | /mɪŋkˈɔːfski/ |
| Hermitian | /hɚmˈɪʃən/ |
| holonomy | /hoʊlˈɑːnəmi/ |
| holonomic | /hˌɑːlənˈɑːmɪk/ |
| abelian | /əbˈiːliən/ |
| non-abelian | /nˌɑːnəbˈiːliən/ |
| Aharonov | /əhˈɑːɹənˌɔːf/ |
| Bohm | /bˈoʊm/ |
| Sylvester | /sɪlvˈɛstɚ/ |
| Coxeter | /kˈɑːksəɾɚ/ |
| triality | /tɹaɪˈæləɾi/ |
| Cartan | /kɑːɹtˈɑːn/ |
| JEPA | /dʒˈɛpə/ |
| RWKV | /ˌɑːɹ dˌʌbəljuː kˌeɪ vˈiː/ |
| GATr | /ɡˈeɪɾɚ/ |
| L-GATr | /ˈɛl ɡˈeɪɾɚ/ |
| CHSH | /sˌiː ˌeɪtʃ ˌɛs ˈeɪtʃ/ |
| softmax | /sˈɔftmæks/ |
| RoPE | /ɹˈoʊp/ |
| Lie | /lˈiː/ |
| Killing (form) | said as written (Wilhelm Killing) |
| S₅ | S five |
| W_Q, W_K, W_V | W Q, W K, W V |
| J†, J Jᵀ | J dagger, J J transpose |
| ⟨q, k⟩ | the dot product of q and k |
| J⁻(x) | J minus of x, the causal past of x |
| P(x, x′) | P of x and x prime |
| κ | kappa |
| ∂H³ | the boundary of H three |
