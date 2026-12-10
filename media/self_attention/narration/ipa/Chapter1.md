# Self-attention, Chapter1: narration in IPA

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
| quaternions | /kwətˈɜːniənz/ |
| quaternion | /kwətˈɜːniən/ |
| biquaternions | /bˌaɪkwətˈɜːniənz/ |
| biquaternion | /bˌaɪkwətˈɜːniən/ |
| biquaternionic | /bˌaɪkwətˌɜːniˈɑːnɪk/ |
| ay | /ˈeɪ/ |
| carriers | /kˈæɹiɚz/ |
| nonlinearity | /nˌɑːnlɪniˈæɹᵻɾi/ |
| linearity | /lˌɪniˈæɹᵻɾi/ |
| linear | /lˈɪniɚ/ |
| Schrödinger's | /ʃɹˈoʊdɪŋɚz/ |
| Schrödinger | /ʃɹˈoʊdɪŋɚ/ |
| Pauli | /pˈaʊli/ |
| pseudoscalar | /sˌuːdoʊskˈeɪlɚ/ |
| bivector | /bˈaɪvɛktɚ/ |
| bivectors | /bˈaɪvɛktɚz/ |
| equivariant | /ˌiːkwɪvˈɛɹiənt/ |
| Equivariant | /ˌiːkwɪvˈɛɹiənt/ |
| interference | /ˌɪntɚfˈɪɹəns/ |
| gluon | /ɡlˈuːɑːn/ |
| disc's | /dˈɪsks/ |
| periodicity | /pˌɪɹiədˈɪsᵻɾi/ |
| adjugate | /ˈædʒʊɡət/ |
| Majorana | /mˌaɪɚɹˈɑːnə/ |
| Bott | /bˈɑːt/ |
| Clifford | /klˈɪfɚd/ |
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

## Chapter1

> A transformer reads text as a sequence of tokens, and each token becomes a vector.

/ɐ tɹænsfˈɔːɹmɚ ɹˈiːdz tˈɛkst æz ɐ sˈiːkwəns ʌv tˈoʊkənz, ænd ˈiːtʃ tˈoʊkən bɪkˌʌmz ɐ vˈɛktɚ./

> From each vector it makes three: a query, a key, and a value.

/fɹʌm ˈiːtʃ vˈɛktɚɹ ɪt mˌeɪks θɹˈiː: ɐ kwˈiəɹi, ɐ kˈiː, ænd ɐ vˈæljuː./

> Each of the three is the token's row vector, x, multiplied on the right by its own learned matrix: the query, q, is x times W Q; the key, k, is x times W K; and the value, v, is x times W V.

/ˈiːtʃ əv ðə θɹˈiː ɪz ðə tˈoʊkənz ɹˈoʊ vˈɛktɚ, ˈɛks, mˌʌltɪplˈaɪd ɔnðə ɹˈaɪt baɪ ɪts ˈoʊn lˈɜːnd mˈeɪtɹɪks: ðə kwˈiəɹi, kjˈuː, ɪz ˈɛks tˈaɪmz dˈʌbəljˌuː kjˈuː; ðə kˈiː, kˈeɪ, ɪz ˈɛks tˈaɪmz dˈʌbəljˌuː kˈeɪ; ænd ðə vˈæljuː, vˈiː, ɪz ˈɛks tˈaɪmz dˈʌbəljˌuː vˈiː./

> The score of token i for token j is q i dot k j, the dot product of query i with key j, divided by the square root of d, the length of these vectors.

/ðə skˈɔːɹ ʌv tˈoʊkən ˈaɪ fɔːɹ tˈoʊkən dʒˈeɪ ɪz kjˈuː ˈaɪ dˈɑːt kˈeɪ dʒˈeɪ, ðə dˈɑːt pɹˈɑːdʌkt ʌv kwˈiəɹi ˈaɪ wɪð kˈiː dʒˈeɪ, dᵻvˈaɪdᵻd baɪ ðə skwˈɛɹ ɹˈuːt ʌv dˈiː, ðə lˈɛŋθ ʌv ðiːz vˈɛktɚz./

> That gives a grid of scores: each row says how much one token attends to each of the others.

/ðæt ɡˈɪvz ɐ ɡɹˈɪd ʌv skˈɔːɹz: ˈiːtʃ ɹˈoʊ sˈɛz hˌaʊ mˈʌtʃ wˈʌn tˈoʊkən ɐtˈɛndz tʊ ˈiːtʃ əv ðɪ ˈʌðɚz./

> In a language model a token may only look backward, so everything above the diagonal is masked out.

/ɪn ɐ lˈæŋɡwɪdʒ mˈɑːdəl ɐ tˈoʊkən mˈeɪ ˈoʊnli lˈʊk bˈækwɚd, sˌoʊ ˈɛvɹɪθˌɪŋ əbˌʌv ðə daɪˈæɡənəl ɪz mˈæskt ˈaʊt./

> Soft max turns each row of scores into weights. Each weight, w i j, is e to the power of the score, s i j, divided by the sum, over every j prime up to i, of e to the s i j prime. So the weights are positive, and each row adds up to one.

/sˈɔft mˈæks tˈɜːnz ˈiːtʃ ɹˈoʊ ʌv skˈɔːɹz ˌɪntʊ wˈeɪts. ˈiːtʃ wˈeɪt, dˈʌbəljˌuː ˈaɪ dʒˈeɪ, ɪz ˈiː tə ðə pˈaʊɚɹ ʌvðə skˈɔːɹ, ˈɛs ˈaɪ dʒˈeɪ, dᵻvˈaɪdᵻd baɪ ðə sˈʌm, ˌoʊvɚɹ ˈɛvɹi dʒˈeɪ pɹˈaɪm ˌʌp tʊ ˈaɪ, ʌv ˈiː tə ðɪ ˈɛs ˈaɪ dʒˈeɪ pɹˈaɪm. sˌoʊ ðə wˈeɪts ɑːɹ pˈɑːzᵻtˌɪv, ænd ˈiːtʃ ɹˈoʊ ˈædz ˈʌp tə wˌʌn./

> The output, y i, for token i is a weighted sum: each value, v j, times its weight, w i j, added up over every token j up to and including i.

/ðɪ ˈaʊtpʊt, wˈaɪ ˈaɪ, fɔːɹ tˈoʊkən ˈaɪ ɪz ɐ wˈeɪɾᵻd sˈʌm: ˈiːtʃ vˈæljuː, vˈiː dʒˈeɪ, tˈaɪmz ɪts wˈeɪt, dˈʌbəljˌuː ˈaɪ dʒˈeɪ, ˈædᵻd ˌʌp ˌoʊvɚɹ ˈɛvɹi tˈoʊkən dʒˈeɪ ˌʌp tʊ ænd ɪŋklˈuːdɪŋ ˈaɪ./

> As the text grows, the keys and values are kept in a cache. The memory is a list that grows with the context.

/æz ðə tˈɛkst ɡɹˈoʊz, ðə kˈiːz ænd vˈæljuːz ɑːɹ kˈɛpt ɪn ɐ kˈæʃ. ðə mˈɛmɚɹi ɪz ɐ lˈɪst ðæt ɡɹˈoʊz wɪððə kˈɑːntɛkst./

> Position enters through rotary encoding: each two-dimensional slice of the query and the key is rotated by an angle proportional to its position.

/pəzˈɪʃən ˈɛntɚz θɹuː ɹˈoʊɾɚɹi ɛŋkˈoʊdɪŋ: ˈiːtʃ tˈuːdᵻmˈɛnʃənəl slˈaɪs ʌvðə kwˈiəɹi ænd ðə kˈiː ɪz ɹoʊtˈeɪɾᵻd baɪ ɐn ˈæŋɡəl pɹəpˈɔːɹʃənəl tʊ ɪts pəzˈɪʃən./

> R i is the rotation for position i. Rotate the query by R i, and the key by R j. Their dot product equals the dot product of the unrotated query, with the key rotated by R of j minus i alone. Only the difference of the positions, the offset, survives.

/ˈɑːɹ ˈaɪ ɪz ðə ɹoʊtˈeɪʃən fɔːɹ pəzˈɪʃən ˈaɪ. ɹoʊtˈeɪt ðə kwˈiəɹi baɪ ˈɑːɹ ˈaɪ, ænd ðə kˈiː baɪ ˈɑːɹ dʒˈeɪ. ðɛɹ dˈɑːt pɹˈɑːdʌkt ˈiːkwəlz ðə dˈɑːt pɹˈɑːdʌkt ʌvðɪ ʌnɹoʊtˈeɪɾᵻd kwˈiəɹi, wɪððə kˈiː ɹoʊtˈeɪɾᵻd baɪ ˈɑːɹ ʌv dʒˈeɪ mˈaɪnəs ˈaɪ ɐlˈoʊn. ˈoʊnli ðə dˈɪfɹəns ʌvðə pəzˈɪʃənz, ðɪ ˈɔfsɛt, sɚvˈaɪvz./

> Keep that identity in mind. It is a statement about transport, and we will come back to it.

/kˈiːp ðæt aɪdˈɛntᵻɾi ɪn mˈaɪnd. ɪɾ ɪz ɐ stˈeɪtmənt ɐbˌaʊt tɹˈænspɔːɹt, ænd wiː wɪl kˈʌm bˈæk tʊ ɪt./
