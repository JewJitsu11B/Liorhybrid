# Self-attention, Chapter2: narration in IPA

The voice reads the IPA lines, not the spelling. Notation is dictionary IPA for General American English: ˈ primary stress, ˌ secondary stress, ː long vowel, ɚ r-coloured schwa, ɾ flapped t/d.

Voice: Piper `en_US-ryan-high`, at 0.8× its default speaking rate. To change a pronunciation, edit the IPA line under its sentence and re-render; an edited line is kept. Delete a line to regenerate it.

## Lexicon

| word | IPA |
|---|---|
| Fano | /fˈɑːnoʊ/ |
| octonions | /ɑːktˈoʊniənz/ |
| octonion | /ɑːktˈoʊniən/ |
| spinors | /spˈaɪnɔːɹz/ |
| spinor | /spˈaɪnɔːɹ/ |
| triality | /tɹaɪˈæləɾi/ |
| Cartan | /kɑːɹtˈɑːn/ |
| Coxeter | /kˈɑːksəɾɚ/ |
| cosets | /kˈoʊsɛts/ |
| coset | /kˈoʊsɛt/ |
| stabiliser | /stˈeɪbəlˌaɪzɚ/ |
| stabilizer | /stˈeɪbəlˌaɪzɚ/ |
| automorphism | /ˌɔːɾəmˈɔːɹfɪzəm/ |
| automorphisms | /ˌɔːɾəmˈɔːɹfɪzəmz/ |
| Lorentz | /lˈɔːɹɛnts/ |
| Minkowski | /mɪŋkˈɔːfski/ |
| Hermitian | /hɚmˈɪʃən/ |
| holonomy | /hoʊlˈɑːnəmi/ |
| holonomic | /hˌɑːlənˈɑːmɪk/ |
| non-abelian | /nˌɑːnəbˈiːliən/ |
| abelian | /əbˈiːliən/ |
| Aharonov | /əhˈɑːɹənˌɔːf/ |
| Bohm | /bˈoʊm/ |
| Sylvester | /sɪlvˈɛstɚ/ |
| Sylvester's | /sɪlvˈɛstɚz/ |
| JEPA | /dʒˈɛpə/ |
| RWKV | /ˌɑːɹ dˌʌbəljuː kˌeɪ vˈiː/ |
| L-GATr | /ˈɛl ɡˈeɪɾɚ/ |
| GATr | /ɡˈeɪɾɚ/ |
| CHSH | /sˌiː ˌeɪtʃ ˌɛs ˈeɪtʃ/ |
| softmax | /sˈɔftmæks/ |
| Softmax | /sˈɔftmæks/ |
| Lie | /lˈiː/ |
| Weyl | /vˈaɪl/ |
| Riemann | /ɹˈiːmɑːn/ |
| RoPE | /ɹˈoʊp/ |
| Noether | /nˈɜːɾɚ/ |
| Kähler | /kˈeɪlɚ/ |
| Schur | /ʃˈʊɹ/ |
| PhysLean | /fˈɪz lˈiːn/ |
| hexagram | /hˈɛksəɡɹˌæm/ |

## Chapter2

> Put the architectures on one map, with four questions.

/pˌʊt ðɪ ˈɑːɹkɪtˌɛktʃɚz ˌɔn wˈʌn mˈæp, wɪð fˈɔːɹ kwˈɛstʃənz./

> What is the memory? What carries the past to the present? What is the score? And do the steps commute?

/wˌʌt ɪz ðə mˈɛmɚɹi? wˌʌt kˈæɹiz ðə pˈæst tə ðə pɹˈɛzənt? wˌʌt ɪz ðə skˈɔːɹ? ænd dˈuː ðə stˈɛps kəmjˈuːt?/

> A transformer: the memory is the cache, the past is carried by a mask and a rotation, the score is a scalar, and the rotations commute.

/ɐ tɹænsfˈɔːɹmɚ: ðə mˈɛmɚɹi ɪz ðə kˈæʃ, ðə pˈæst ɪz kˈæɹid baɪ ɐ mˈæsk ænd ɐ ɹoʊtˈeɪʃən, ðə skˈɔːɹ ɪz ɐ skˈeɪlɚ, ænd ðə ɹoʊtˈeɪʃənz kəmjˈuːt./

> JEPA predicts the representation of a hidden or future part from the visible part, in embedding space rather than in tokens.

/dʒˈɛpə pɹɪdˈɪkts ðə ɹˌɛpɹᵻzˈɛntˈeɪʃən əvə hˈɪdən ɔːɹ fjˈuːtʃɚ pˈɑːɹt fɹʌmðə vˈɪzᵻbəl pˈɑːɹt, ɪn ɛmbˈɛdɪŋ spˈeɪs ɹˈæðɚ ðɐn ɪn tˈoʊkənz./

> Its question is what to predict, not how to remember. It sits on a different axis of the map.

/ɪts kwˈɛstʃən ɪz wʌt tə pɹɪdˈɪkt, nˌɑːt hˌaʊ tə ɹᵻmˈɛmbɚ. ɪt sˈɪts ˌɔn ɐ dˈɪfɹənt ˈæksɪs ʌvðə mˈæp./

> State-space models such as S four and Mamba keep a fixed-size state and update it at every step: the new state is a transition matrix times the old one, plus a term from the new input.

/stˈeɪtspˈeɪs mˈɑːdəlz sˈʌtʃ ɐz ˈɛs fˈɔːɹ ænd mˈæmbə kˈiːp ɐ fˈɪkstsˈaɪz stˈeɪt ænd ˈʌpdeɪt ɪɾ æɾ ˈɛvɹi stˈɛp: ðə nˈuː stˈeɪt ɪz ɐ tɹænsˈɪʃən mˈeɪtɹɪks tˈaɪmz ðɪ ˈoʊld wˌʌn, plˈʌs ɐ tˈɜːm fɹʌmðə nˈuː ˈɪnpʊt./

> In Mamba the transition matrices are diagonal, so they commute. The order in which they are multiplied cannot be seen in the product.

/ɪn mˈæmbə ðə tɹænsˈɪʃən mˈeɪtɹɪsˌiːz ɑːɹ daɪˈæɡənəl, sˌoʊ ðeɪ kəmjˈuːt. ðɪ ˈɔːɹdɚ ɪnwˌɪtʃ ðeɪ ɑːɹ mˌʌltɪplˈaɪd kænˈɑːt biː sˈiːn ɪnðə pɹˈɑːdʌkt./

> That is a real limit: under standard complexity assumptions, these state-space models cannot track the state of a non-solvable group such as S five.

/ðæt ɪz ɐ ɹˈiːəl lˈɪmɪt: ˌʌndɚ stˈændɚd kəmplˈɛksᵻɾi ɐsˈʌmpʃənz, ðiːz stˈeɪtspˈeɪs mˈɑːdəlz kænˈɑːt tɹˈæk ðə stˈeɪt əvə nˈɑːnsˈɑːlvəbəl ɡɹˈuːp sˈʌtʃ ɐz ˈɛs fˈaɪv./

> Linear recurrences whose transitions do not commute, such as Delta Net and R W K V seven, can track such states when their eigenvalues may be negative. Order becomes part of the state.

/lˈɪnɪɹ ɹᵻkˈɜːɹənsᵻz hˌuːz tɹænsˈɪʃənz duːnˌɑːt kəmjˈuːt, sˈʌtʃ ɐz dˈɛltə nˈɛt ænd ˈɑːɹ dˈʌbəljˌuː kˈeɪ vˈiː sˈɛvən, kæn tɹˈæk sˈʌtʃ stˈeɪts wɛn ðɛɹ ˈaɪdʒənvˌæljuːz mˈeɪ biː nˈɛɡətˌɪv. ˈɔːɹdɚ bɪkˌʌmz pˈɑːɹt ʌvðə stˈeɪt./

> Clifford networks replace the dot product with the geometric product, and keep the whole multivector.

/klˈɪfɚd nˈɛtwɜːks ɹᵻplˈeɪs ðə dˈɑːt pɹˈɑːdʌkt wɪððə dʒˌiːoʊmˈɛtɹɪk pɹˈɑːdʌkt, ænd kˈiːp ðə hˈoʊl mˌʌltɪvˈɛktɚ./

> The Geometric Algebra Transformer, and its Lorentz version, score with an invariant inner product built into the algebra.

/ðə dʒˌiːoʊmˈɛtɹɪk ˈældʒᵻbɹə tɹænsfˈɔːɹmɚ, ænd ɪts lˈɔːɹɛnts vˈɜːʒən, skˈɔːɹ wɪð ɐn ɪnvˈɛɹiənt ˈɪnɚ pɹˈɑːdʌkt bˈɪlt ˌɪntʊ ðɪ ˈældʒᵻbɹə./

> Lorentz Net and other Lorentz-group networks score with the Minkowski product: one plus sign and three minus signs.

/lˈɔːɹɛnts nˈɛt ænd ˈʌðɚ lˈɔːɹɛntsɡɹˈuːp nˈɛtwɜːks skˈɔːɹ wɪð ðə mɪŋkˈɔːfski pɹˈɑːdʌkt: wˈʌn plˈʌs sˈaɪn ænd θɹˈiː mˈaɪnəs sˈaɪnz./

> Gauge-equivariant networks carry features across a surface by parallel transport.

/ɡˈeɪdʒɪkwˈɪvɛɹˌiənt nˈɛtwɜːks kˈæɹi fˈiːtʃɚz əkɹˌɑːs ɐ sˈɜːfɪs baɪ pˈæɹəlˌɛl tɹˈænspɔːɹt./

> Each of these keeps one part of the structure. None keeps all of it at once: a causal past, a non-abelian transport, an indefinite form, and readouts forced by the algebra.

/ˈiːtʃ əv ðiːz kˈiːps wˈʌn pˈɑːɹt ʌvðə stɹˈʌktʃɚ. nˈʌn kˈiːps ˈɔːl ʌv ɪɾ ɐtwˈʌns: ɐ kˈɔːzəl pˈæst, ɐ nˌɑːnəbˈiːliən tɹˈænspɔːɹt, ɐn ɪndˈɛfɪnət fˈɔːɹm, ænd ɹˈiːdaʊts fˈɔːɹst baɪ ðɪ ˈældʒᵻbɹə./
