# Self-attention, Chapter7: narration in IPA

The voice reads the IPA lines, not the spelling. Notation is dictionary IPA for General American English: ˈ primary stress, ˌ secondary stress, ː long vowel, ɚ r-coloured schwa, ɾ flapped t/d.

Voice: Piper `en_US-ryan-high`, at 0.8× its default speaking rate. To change a pronunciation, edit the IPA line under its sentence and re-render; an edited line is kept. Delete a line to regenerate it.

## Lexicon

| word | IPA |
|---|---|
| Fano | /fˈɑːnoʊ/ |
| octonions | /ɑːktˈoʊniənz/ |
| octonion | /ɑːktˈoʊniən/ |
| spinors | /spˈaɪnɚz/ |
| spinor | /spˈaɪnɚ/ |
| wind | /wˈaɪnd/ |
| winds | /wˈaɪndz/ |
| winding | /wˈaɪndɪŋ/ |
| windings | /wˈaɪndɪŋz/ |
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

## Chapter7

> In attention, the nonlinearity is softmax, and it is a choice.

/ɪn ɐtˈɛnʃən, ðə nˌɑːnlɪnˈɪɹᵻɾi ɪz sˈɔftmæks, ænd ɪɾ ɪz ɐ tʃˈɔɪs./

> Here it is forced. Under the symmetries of the carrier, no linear map takes it to the Hermitian slice, and the quadratic maps that do are all multiples of one: the closure, the carrier times its own conjugate transpose.

/hˈɪɹ ɪɾ ɪz fˈɔːɹst. ˌʌndɚ ðə sˈɪmətɹiz ʌvðə kˈæɹiɚ, nˈoʊ lˈɪnɪɹ mˈæp tˈeɪks ɪt tuː ðə hɚmˈɪʃən slˈaɪs, ænd ðə kwɑːdɹˈæɾɪk mˈæps ðæt dˈuː ɑːɹ ˈɔːl mˌʌltɪpəlz ʌv wˌʌn: ðə klˈoʊʒɚ, ðə kˈæɹiɚ tˈaɪmz ɪts ˈoʊn kˈɑːndʒuːɡˌeɪt tɹænspˈoʊz./

> From the closure come three readouts: Born from the trace, Lorentz from the determinant, and Killing from the Lie bracket.

/fɹʌmðə klˈoʊʒɚ kˈʌm θɹˈiː ɹˈiːdaʊts: bˈɔːɹn fɹʌmðə tɹˈeɪs, lˈɔːɹɛnts fɹʌmðə dɪtˈɜːmɪnənt, ænd kˈɪlɪŋ fɹʌm ðə lˈiː bɹˈækɪt./

> Real convex scores obey the classical bound of two in the C H S H test. The closure of two carriers reaches two times the square root of two.

/ɹˈiːəl kɑːnvˈɛks skˈɔːɹz oʊbˈeɪ ðə klˈæsɪkəl bˈaʊnd ʌv tˈuː ɪnðə sˈiː ˈeɪtʃ ˈɛs ˈeɪtʃ tˈɛst. ðə klˈoʊʒɚɹ ʌv tˈuː kˈæɹɪɹz ɹˈiːtʃᵻz tˈuː tˈaɪmz ðə skwˈɛɹ ɹˈuːt ʌv tˈuː./

> So, once more: dot-product attention is the scalar part of a product, read by one fixed observer, transported flatly along a line, and mixed with real weights.

/sˈoʊ, wˈʌns mˈɔːɹ: dˈɑːtpɹˈɑːdʌkt ɐtˈɛnʃən ɪz ðə skˈeɪlɚ pˈɑːɹt əvə pɹˈɑːdʌkt, ɹˈɛd baɪ wˈʌn fˈɪkst əbzˈɜːvɚ, tɹænspˈɔːɹɾᵻd flˈætli ɐlˈɔŋ ɐ lˈaɪn, ænd mˈɪkst wɪð ɹˈiːəl wˈeɪts./

> Lift each restriction, and what is left is a field: a causal past, a curved non-abelian transport, an indefinite form with a light cone, and readouts the algebra forces.

/lˈɪft ˈiːtʃ ɹᵻstɹˈɪkʃən, ænd wʌt ɪz lˈɛft ɪz ɐ fˈiːld: ɐ kˈɔːzəl pˈæst, ɐ kˈɜːvd nˌɑːnəbˈiːliən tɹˈænspɔːɹt, ɐn ɪndˈɛfɪnət fˈɔːɹm wɪð ɐ lˈaɪt kˈoʊn, ænd ɹˈiːdaʊts ðɪ ˈældʒᵻbɹə fˈɔːɹsᵻz./
