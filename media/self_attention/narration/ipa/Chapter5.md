# Self-attention, Chapter5: narration in IPA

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

## Chapter5

> Back to rotary encoding. Moving along the positions rotates the vector step by step: transport along a line, and the steps commute.

/bˈæk tə ɹˈoʊɾɚɹi ɛŋkˈoʊdɪŋ. mˈuːvɪŋ ɐlˈɔŋ ðə pəzˈɪʃənz ɹoʊtˈeɪts ðə vˈɛktɚ stˈɛp baɪ stˈɛp: tɹˈænspɔːɹt ɐlˈɔŋ ɐ lˈaɪn, ænd ðə stˈɛps kəmjˈuːt./

> A line has no loops that cannot be shrunk, and the connection has no curvature, so every loop brings the vector back unchanged.

/ɐ lˈaɪn hɐz nˈoʊ lˈuːps ðæt kænˈɑːt biː ʃɹˈʌŋk, ænd ðə kənˈɛkʃən hɐz nˈoʊ kˈɜːvətʃɚ, sˌoʊ ˈɛvɹi lˈuːp bɹˈɪŋz ðə vˈɛktɚ bˈæk ʌntʃˈeɪndʒd./

> That is why only the offset survives. The route between two positions leaves no trace.

/ðæt ɪz wˌaɪ ˈoʊnli ðɪ ˈɔfsɛt sɚvˈaɪvz. ðə ɹˈaʊt bᵻtwˌiːn tˈuː pəzˈɪʃənz lˈiːvz nˈoʊ tɹˈeɪs./

> In the lift, the past is not a line. It is the causal past of an event: every event that can send a signal to it.

/ɪnðə lˈɪft, ðə pˈæst ɪz nˌɑːɾə lˈaɪn. ɪɾ ɪz ðə kˈɔːzəl pˈæst əvən ᵻvˈɛnt: ˈɛvɹi ᵻvˈɛnt ðæt kæn sˈɛnd ɐ sˈɪɡnəl tʊ ɪt./

> A carrier at a past event is brought to the present by a transport along a causal path.

/ɐ kˈæɹiɚɹ æɾə pˈæst ᵻvˈɛnt ɪz bɹˈɔːt tə ðə pɹˈɛzənt baɪ ɐ tɹˈænspɔːɹt ɐlˈɔŋ ɐ kˈɔːzəl pˈæθ./

> Two routes from the same past event can disagree.

/tˈuː ɹˈaʊts fɹʌmðə sˈeɪm pˈæst ᵻvˈɛnt kæn dˌɪsɐɡɹˈiː./

> Around a small loop, the disagreement is curvature: the carrier comes back turned, by the field strength times the area enclosed.

/ɚɹˈaʊnd ɐ smˈɔːl lˈuːp, ðə dˌɪsɐɡɹˈiːmənt ɪz kˈɜːvətʃɚ: ðə kˈæɹiɚ kˈʌmz bˈæk tˈɜːnd, baɪ ðə fˈiːld stɹˈɛŋθ tˈaɪmz ðɪ ˈɛɹiə ɛŋklˈoʊzd./

> Around a loop that cannot be shrunk, a difference can survive with no field on the path at all. That is the Aharonov Bohm effect.

/ɚɹˈaʊnd ɐ lˈuːp ðæt kænˈɑːt biː ʃɹˈʌŋk, ɐ dˈɪfɹəns kæn sɚvˈaɪv wɪð nˈoʊ fˈiːld ɔnðə pˈæθ æɾ ˈɔːl. ðæt ˈɪz ðɪ əhˈɑːɹənˌɔːf bˈoʊm ɪfˈɛkt./

> Two paths around a flux tube interfere. The brightness at the screen swings between four and zero as the flux grows, though no field touches either path.

/tˈuː pˈæθs ɚɹˈaʊnd ɐ flˈʌks tˈuːb ˌɪntəfˈɪɹ. ðə bɹˈaɪtnəs æt ðə skɹˈiːn swˈɪŋz bᵻtwˌiːn fˈɔːɹ ænd zˈiəɹoʊ æz ðə flˈʌks ɡɹˈoʊz, ðˌoʊ nˈoʊ fˈiːld tˈʌtʃᵻz ˈiːðɚ pˈæθ./

> When the transports do not commute, order matters: going along one path and then another is not the same as the reverse.

/wˌɛn ðə tɹˈænspɔːɹts duːnˌɑːt kəmjˈuːt, ˈɔːɹdɚ mˈæɾɚz: ɡˌoʊɪŋ ɐlˈɔŋ wˈʌn pˈæθ ænd ðˈɛn ɐnˈʌðɚɹ ɪz nˌɑːt ðə sˈeɪm æz ðə ɹᵻvˈɜːs./

> The same past events, carried in two causal orders, arrive as different carriers.

/ðə sˈeɪm pˈæst ᵻvˈɛnts, kˈæɹid ɪn tˈuː kˈɔːzəl ˈɔːɹdɚz, ɚɹˈaɪv æz dˈɪfɹənt kˈæɹɪɹz./

> In a state space model like Mamba, the transition matrices are diagonal, so they commute: their product does not depend on the order.

/ɪn ɐ stˈeɪt spˈeɪs mˈɑːdəl lˈaɪk mˈæmbə, ðə tɹænsˈɪʃən mˈeɪtɹɪsˌiːz ɑːɹ daɪˈæɡənəl, sˌoʊ ðeɪ kəmjˈuːt: ðɛɹ pɹˈɑːdʌkt dʌznˌɑːt dᵻpˈɛnd ɔnðɪ ˈɔːɹdɚ./

> So this memory records the order of events in the transport itself, not in an index.

/sˌoʊ ðɪs mˈɛmɚɹi ɹˈɛkɚdz ðɪ ˈɔːɹdɚɹ ʌv ᵻvˈɛnts ɪnðə tɹˈænspɔːɹt ɪtsˈɛlf, nˌɑːt ɪn ɐn ˈɪndɛks./

> And it is stateful. The closure of the carrier with itself re-enters the law as the current, so the state is the accumulated, transported closure, not a cache of tokens.

/ænd ɪɾ ɪz stˈeɪtfəl. ðə klˈoʊʒɚɹ ʌvðə kˈæɹiɚ wɪð ɪtsˈɛlf ɹˌiːˈɛntɚz ðə lˈɔː æz ðə kˈɜːɹənt, sˌoʊ ðə stˈeɪt ɪz ðɪ ɐkjˈuːmjʊlˌeɪɾᵻd, tɹænspˈɔːɹɾᵻd klˈoʊʒɚ, nˌɑːɾə kˈæʃ ʌv tˈoʊkənz./
