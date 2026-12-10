# Self-attention, Chapter1: narration in IPA

The voice reads the IPA lines, not the spelling. Notation is dictionary IPA for General American English: ˈ primary stress, ˌ secondary stress, ː long vowel, ɚ r-coloured schwa, ɾ flapped t/d.

Voice: Piper `en_US-ryan-high`, at 0.8× its default speaking rate. To change a pronunciation, edit the IPA line under its sentence and re-render; an edited line is kept. Delete a line to regenerate it.

## Lexicon

| word | IPA |
|---|---|
| Fano | /fˈɑːnoʊ/ |
| octonions | /ɑːktˈoʊniənz/ |
| octonion | /ɑːktˈoʊniən/ |
| spinors | /spˈɪnɚz/ |
| spinor | /spˈɪnɚ/ |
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

## Chapter1

> A transformer reads text as a sequence of tokens, and each token becomes a vector.

/ɐ tɹænsfˈɔːɹmɚ ɹˈiːdz tˈɛkst æz ɐ sˈiːkwəns ʌv tˈoʊkənz, ænd ˈiːtʃ tˈoʊkən bɪkˌʌmz ɐ vˈɛktɚ./

> From each vector it makes three: a query, a key, and a value.

/fɹʌm ˈiːtʃ vˈɛktɚɹ ɪt mˌeɪks θɹˈiː: ɐ kwˈiəɹi, ɐ kˈiː, ænd ɐ vˈæljuː./

> q equals W Q times x, k equals W K times x, and v equals W V times x. Three learned linear maps.

/kjˈuː ˈiːkwəlz dˈʌbəljˌuː kjˈuː tˈaɪmz ˈɛks, kˈeɪ ˈiːkwəlz dˈʌbəljˌuː kˈeɪ tˈaɪmz ˈɛks, ænd vˈiːʲ ˈiːkwəlz dˈʌbəljˌuː vˈiː tˈaɪmz ˈɛks. θɹˈiː lˈɜːnd lˈɪnɪɹ mˈæps./

> Each query is compared with every key by a dot product, scaled by one over the square root of the dimension.

/ˈiːtʃ kwˈiəɹiʲ ɪz kəmpˈɛɹd wɪð ˈɛvɹi kˈiː baɪ ɐ dˈɑːt pɹˈɑːdʌkt, skˈeɪld baɪ wˈʌn ˌoʊvɚ ðə skwˈɛɹ ɹˈuːt ʌvðə dᵻmˈɛnʃən./

> That gives a grid of scores: row i says how much token i attends to token j.

/ðæt ɡˈɪvz ɐ ɡɹˈɪd ʌv skˈɔːɹz: ɹˈoʊ ˈaɪ sˈɛz hˌaʊ mˈʌtʃ tˈoʊkən ˈaɪ ɐtˈɛndz tə tˈoʊkən dʒˈeɪ./

> In a language model a token may only look backward, so everything above the diagonal is masked out.

/ɪn ɐ lˈæŋɡwɪdʒ mˈɑːdəl ɐ tˈoʊkən mˈeɪ ˈoʊnli lˈʊk bˈækwɚd, sˌoʊ ˈɛvɹɪθˌɪŋ əbˌʌv ðə daɪˈæɡənəl ɪz mˈæskt ˈaʊt./

> Soft max turns each row into weights that are positive and sum to one.

/sˈɔft mˈæks tˈɜːnz ˈiːtʃ ɹˈoʊ ˌɪntʊ wˈeɪts ðæt ɑːɹ pˈɑːzᵻtˌɪv ænd sˈʌm tə wˌʌn./

> The output for token i is the weighted sum of the values.

/ðɪʲ ˈaʊtpʊt fɔːɹ tˈoʊkən ˈaɪ ɪz ðə wˈeɪɾᵻd sˈʌm ʌvðə vˈæljuːz./

> As the text grows, the keys and values are kept in a cache. The memory is a list that grows with the context.

/æz ðə tˈɛkst ɡɹˈoʊz, ðə kˈiːz ænd vˈæljuːz ɑːɹ kˈɛpt ɪn ɐ kˈæʃ. ðə mˈɛmɚɹiʲ ɪz ɐ lˈɪst ðæt ɡɹˈoʊz wɪððə kˈɑːntɛkst./

> Position enters through rotary encoding: each two-dimensional slice of q and k is rotated by an angle proportional to its position.

/pəzˈɪʃən ˈɛntɚz θɹuː ɹˈoʊɾɚɹiʲ ɛŋkˈoʊdɪŋ: ˈiːtʃ tˈuːdᵻmˈɛnʃənəl slˈaɪs ʌv kjˈuː ænd kˈeɪ ɪz ɹoʊtˈeɪɾᵻd baɪ ɐn ˈæŋɡəl pɹəpˈɔːɹʃənəl tʊ ɪts pəzˈɪʃən./

> Because rotations compose, the dot product of R i q with R j k equals the dot product of q with R j minus i, k. Only the offset, j minus i, survives.

/bɪkˈʌz ɹoʊtˈeɪʃənz kəmpˈoʊz, ðə dˈɑːt pɹˈɑːdʌkt ʌv ˈɑːɹ ˈaɪ kjˈuː wɪð ˈɑːɹ dʒˈeɪ kˈeɪ ˈiːkwəlz ðə dˈɑːt pɹˈɑːdʌkt ʌv kjˈuː wɪð ˈɑːɹ dʒˈeɪ mˈaɪnəs ˈaɪ, kˈeɪ. ˈoʊnli ðɪʲ ˈɔfsɛt, dʒˈeɪ mˈaɪnəs ˈaɪ, sɚvˈaɪvz./

> Keep that identity in mind. It is a statement about transport, and we will come back to it.

/kˈiːp ðæt aɪdˈɛntᵻɾiʲ ɪn mˈaɪnd. ɪɾ ɪz ɐ stˈeɪtmənt ɐbˌaʊt tɹˈænspɔːɹt, ænd wiː wɪl kˈʌm bˈæk tʊ ɪt./
