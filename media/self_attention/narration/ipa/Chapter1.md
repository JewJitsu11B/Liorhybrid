# Self-attention, Chapter1: narration in IPA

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

## Chapter1

> A transformer reads text as a sequence of tokens, and each token becomes a vector.

/ɐ tɹænsfˈɔːɹmɚ ɹˈiːdz tˈɛkst æz ɐ sˈiːkwəns ʌv tˈoʊkənz, ænd ˈiːtʃ tˈoʊkən bɪkˌʌmz ɐ vˈɛktɚ./

> From each vector it makes three: a query, a key, and a value.

/fɹʌm ˈiːtʃ vˈɛktɚɹ ɪt mˌeɪks θɹˈiː: ɐ kwˈiəɹi, ɐ kˈiː, ænd ɐ vˈæljuː./

> Each of the three is the token's vector multiplied by its own learned matrix: one for queries, one for keys, and one for values.

/ˈiːtʃ əv ðə θɹˈiː ɪz ðə tˈoʊkənz vˈɛktɚ mˌʌltɪplˈaɪd baɪ ɪts ˈoʊn lˈɜːnd mˈeɪtɹɪks: wˈʌn fɔːɹ kwˈiəɹɪz, wˈʌn fɔːɹ kˈiːz, ænd wˈʌn fɔːɹ vˈæljuːz./

> Each query is compared with every key by a dot product, scaled by one over the square root of the dimension.

/ˈiːtʃ kwˈiəɹiʲ ɪz kəmpˈɛɹd wɪð ˈɛvɹi kˈiː baɪ ɐ dˈɑːt pɹˈɑːdʌkt, skˈeɪld baɪ wˈʌn ˌoʊvɚ ðə skwˈɛɹ ɹˈuːt ʌvðə dᵻmˈɛnʃən./

> That gives a grid of scores: each row says how much one token attends to each of the others.

/ðæt ɡˈɪvz ɐ ɡɹˈɪd ʌv skˈɔːɹz: ˈiːtʃ ɹˈoʊ sˈɛz hˌaʊ mˈʌtʃ wˈʌn tˈoʊkən ɐtˈɛndz tʊ ˈiːtʃ əv ðɪ ˈʌðɚz./

> In a language model a token may only look backward, so everything above the diagonal is masked out.

/ɪn ɐ lˈæŋɡwɪdʒ mˈɑːdəl ɐ tˈoʊkən mˈeɪ ˈoʊnli lˈʊk bˈækwɚd, sˌoʊ ˈɛvɹɪθˌɪŋ əbˌʌv ðə daɪˈæɡənəl ɪz mˈæskt ˈaʊt./

> Soft max turns each row into weights that are positive and sum to one.

/sˈɔft mˈæks tˈɜːnz ˈiːtʃ ɹˈoʊ ˌɪntʊ wˈeɪts ðæt ɑːɹ pˈɑːzᵻtˌɪv ænd sˈʌm tə wˌʌn./

> The output for each token is the weighted sum of the values.

/ðɪ ˈaʊtpʊt fɔːɹ ˈiːtʃ tˈoʊkən ɪz ðə wˈeɪɾᵻd sˈʌm ʌvðə vˈæljuːz./

> As the text grows, the keys and values are kept in a cache. The memory is a list that grows with the context.

/æz ðə tˈɛkst ɡɹˈoʊz, ðə kˈiːz ænd vˈæljuːz ɑːɹ kˈɛpt ɪn ɐ kˈæʃ. ðə mˈɛmɚɹiʲ ɪz ɐ lˈɪst ðæt ɡɹˈoʊz wɪððə kˈɑːntɛkst./

> Position enters through rotary encoding: each two-dimensional slice of the query and the key is rotated by an angle proportional to its position.

/pəzˈɪʃən ˈɛntɚz θɹuː ɹˈoʊɾɚɹi ɛŋkˈoʊdɪŋ: ˈiːtʃ tˈuːdᵻmˈɛnʃənəl slˈaɪs ʌvðə kwˈiəɹi ænd ðə kˈiː ɪz ɹoʊtˈeɪɾᵻd baɪ ɐn ˈæŋɡəl pɹəpˈɔːɹʃənəl tʊ ɪts pəzˈɪʃən./

> Rotations compose. Rotate the query by its position and the key by its position, and their dot product is the same as rotating only the key, by the difference of the two positions. Only that difference, the offset, survives.

/ɹoʊtˈeɪʃənz kəmpˈoʊz. ɹoʊtˈeɪt ðə kwˈiəɹi baɪ ɪts pəzˈɪʃən ænd ðə kˈiː baɪ ɪts pəzˈɪʃən, ænd ðɛɹ dˈɑːt pɹˈɑːdʌkt ɪz ðə sˈeɪm æz ɹoʊtˈeɪɾɪŋ ˈoʊnli ðə kˈiː, baɪ ðə dˈɪfɹəns ʌvðə tˈuː pəzˈɪʃənz. ˈoʊnli ðæt dˈɪfɹəns, ðɪ ˈɔfsɛt, sɚvˈaɪvz./

> Keep that identity in mind. It is a statement about transport, and we will come back to it.

/kˈiːp ðæt aɪdˈɛntᵻɾiʲ ɪn mˈaɪnd. ɪɾ ɪz ɐ stˈeɪtmənt ɐbˌaʊt tɹˈænspɔːɹt, ænd wiː wɪl kˈʌm bˈæk tʊ ɪt./
