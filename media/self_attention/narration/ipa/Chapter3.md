# Self-attention, Chapter3: narration in IPA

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

## Chapter3

> Dot-product attention is the scalar part of a product, read by one fixed observer, transported flatly along a line, and mixed with real weights.

/dˈɑːtpɹˈɑːdʌkt ɐtˈɛnʃən ɪz ðə skˈeɪlɚ pˈɑːɹt əvə pɹˈɑːdʌkt, ɹˈiːd baɪ wˈʌn fˈɪkst əbzˈɜːvɚ, tɹænspˈɔːɹɾᵻd flˈætli ɐlˈɔŋ ɐ lˈaɪn, ænd mˈɪkst wɪð ɹˈiːəl wˈeɪts./

> Take the five restrictions one at a time.

/tˈeɪk ðə fˈaɪv ɹᵻstɹˈɪkʃənz wˈʌn æɾə tˈaɪm./

> One: the transpose. Over the real numbers the transpose is the adjoint. Over the complex numbers they part.

/wˌʌn: ðə tɹænspˈoʊz. ˌoʊvɚ ðə ɹˈiːəl nˈʌmbɚz ðə tɹænspˈoʊz ɪz ðɪ ɐdʒˈɔɪnt. ˌoʊvɚ ðə kˈɑːmplɛks nˈʌmbɚz ðeɪ pˈɑːɹt./

> Multiply a complex matrix by its plain transpose, and the trace can be zero even when the matrix is not. With the conjugate transpose, the trace is zero only for the zero matrix.

/mˌʌltɪplˈaɪ ɐ kˈɑːmplɛks mˈeɪtɹɪks baɪ ɪts plˈeɪn tɹænspˈoʊz, ænd ðə tɹˈeɪs kæn biː zˈiəɹoʊ ˈiːvən wɛn ðə mˈeɪtɹɪks ɪz nˈɑːt. wɪððə kˈɑːndʒuːɡˌeɪt tɹænspˈoʊz, ðə tɹˈeɪs ɪz zˈiəɹoʊ ˈoʊnli fɚðə zˈiəɹoʊ mˈeɪtɹɪks./

> So the transpose splits in two: the dagger for the closure, which gives Born, and the adjugate for the form, which gives Lorentz.

/sˌoʊ ðə tɹænspˈoʊz splˈɪts ɪn tˈuː: ðə dˈæɡɚ fɚðə klˈoʊʒɚ, wˌɪtʃ ɡˈɪvz bˈɔːɹn, ænd ðɪ ɐdʒˈuːɡeɪt fɚðə fˈɔːɹm, wˌɪtʃ ɡˈɪvz lˈɔːɹɛnts./

> Two: the rest of the product. The product of two carriers has eight real components, and the score keeps one.

/tˈuː: ðə ɹˈɛst ʌvðə pɹˈɑːdʌkt. ðə pɹˈɑːdʌkt ʌv tˈuː kˈæɹɪɹz hɐz ˈeɪt ɹˈiːəl kəmpˈoʊnənts, ænd ðə skˈɔːɹ kˈiːps wˌʌn./

> For two vectors, the geometric product is the dot product plus the wedge: the plane of the pair, with its sense of turning. Attention keeps the dot and drops the wedge.

/fɔːɹ tˈuː vˈɛktɚz, ðə dʒˌiːoʊmˈɛtɹɪk pɹˈɑːdʌkt ɪz ðə dˈɑːt pɹˈɑːdʌkt plˈʌs ðə wˈɛdʒ: ðə plˈeɪn ʌvðə pˈɛɹ, wɪð ɪts sˈɛns ʌv tˈɜːnɪŋ. ɐtˈɛnʃən kˈiːps ðə dˈɑːt ænd dɹˈɑːps ðə wˈɛdʒ./

> Every key rotated about the query scores the same.

/ˈɛvɹi kˈiː ɹoʊtˈeɪɾᵻd ɐbˌaʊt ðə kwˈiəɹi skˈɔːɹz ðə sˈeɪm./

> Three: normalization. Cosine attention divides out the scale, and forgets the Born weight. Plain scaling by one over the square root of the dimension keeps it.

/θɹˈiː: nˌɔːɹməlᵻzˈeɪʃən. kˈoʊsaɪn ɐtˈɛnʃən dᵻvˈaɪdz ˈaʊt ðə skˈeɪl, ænd fɚɡˈɛts ðə bˈɔːɹn wˈeɪt. plˈeɪn skˈeɪlɪŋ baɪ wˈʌn ˌoʊvɚ ðə skwˈɛɹ ɹˈuːt ʌvðə dᵻmˈɛnʃən kˈiːps ɪt./

> Four: the signature. A positive-definite score has no null cone, so causality has to be imposed from outside, by a mask.

/fˈɔːɹ: ðə sˈɪɡnɪtʃɚ. ɐ pˈɑːzᵻtˌɪvdˈɛfɪnət skˈɔːɹ hɐz nˈoʊ nˈʌl kˈoʊn, sˌoʊ kɔːzˈælᵻɾi hɐz təbi ɪmpˈoʊzd fɹʌm aʊtsˈaɪd, baɪ ɐ mˈæsk./

> Five: phase. Softmax weights add as probabilities, never as amplitudes, so the interference term between two paths cannot occur.

/fˈaɪv: fˈeɪz. sˈɔftmæks wˈeɪts ˈæd æz pɹˌɑːbəbˈɪlᵻɾiz, nˈɛvɚɹ æz ˈæmplɪtˌuːdz, sˌoʊ ðɪ ˌɪntəfˈɪɹəns tˈɜːm bᵻtwˌiːn tˈuː pˈæθs kænˈɑːt əkˈɜː./
