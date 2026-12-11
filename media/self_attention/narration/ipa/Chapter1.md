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
| Majorana | /mˌɑːjoʊɹˈɑːnə/ |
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

> Each of the three is the token's row vector, x, times its own learned matrix: q equals x W sub Q, k equals x W sub K, and v equals x W sub V.

/ˈiːtʃ əv ðə θɹˈiː ɪz ðə tˈoʊkənz ɹˈoʊ vˈɛktɚ, ˈɛks, tˈaɪmz ɪts ˈoʊn lˈɜːnd mˈeɪtɹɪks: kjˈuː ˈiːkwəlz ˈɛks dˈʌbəljˌuː sˈʌb kjˈuː, kˈeɪ ˈiːkwəlz ˈɛks dˈʌbəljˌuː sˈʌb kˈeɪ, ænd vˈiː ˈiːkwəlz ˈɛks dˈʌbəljˌuː sˈʌb vˈiː./

> The score of token i for token j is q sub i dot k sub j, over the square root of d, where d is the length of these vectors.

/ðə skˈɔːɹ ʌv tˈoʊkən ˈaɪ fɔːɹ tˈoʊkən dʒˈeɪ ɪz kjˈuː sˈʌb ˈaɪ dˈɑːt kˈeɪ sˈʌb dʒˈeɪ, ˌoʊvɚ ðə skwˈɛɹ ɹˈuːt ʌv dˈiː, wˌɛɹ dˈiː ɪz ðə lˈɛŋθ ʌv ðiːz vˈɛktɚz./

> That gives a grid of scores: each row says how much one token attends to each of the others.

/ðæt ɡˈɪvz ɐ ɡɹˈɪd ʌv skˈɔːɹz: ˈiːtʃ ɹˈoʊ sˈɛz hˌaʊ mˈʌtʃ wˈʌn tˈoʊkən ɐtˈɛndz tʊ ˈiːtʃ əv ðɪ ˈʌðɚz./

> In a language model a token may only look backward, so everything above the diagonal is masked out.

/ɪn ɐ lˈæŋɡwɪdʒ mˈɑːdəl ɐ tˈoʊkən mˈeɪ ˈoʊnli lˈʊk bˈækwɚd, sˌoʊ ˈɛvɹɪθˌɪŋ əbˌʌv ðə daɪˈæɡənəl ɪz mˈæskt ˈaʊt./

> Soft max turns each row of scores into weights: w sub i j equals e to the s sub i j, over the sum, over j prime, of e to the s sub i j prime. The weights are positive, and each row adds up to one.

/sˈɔft mˈæks tˈɜːnz ˈiːtʃ ɹˈoʊ ʌv skˈɔːɹz ˌɪntʊ wˈeɪts: dˈʌbəljˌuː sˈʌb ˈaɪ dʒˈeɪ ˈiːkwəlz ˈiː tə ðɪ ˈɛs sˈʌb ˈaɪ dʒˈeɪ, ˌoʊvɚ ðə sˈʌm, ˌoʊvɚ dʒˈeɪ pɹˈaɪm, ʌv ˈiː tə ðɪ ˈɛs sˈʌb ˈaɪ dʒˈeɪ pɹˈaɪm. ðə wˈeɪts ɑːɹ pˈɑːzᵻtˌɪv, ænd ˈiːtʃ ɹˈoʊ ˈædz ˈʌp tə wˌʌn./

> The output is y sub i equals the sum, over j up to i, of w sub i j times v sub j.

/ðɪ ˈaʊtpʊt ɪz wˈaɪ sˈʌb ˈaɪ ˈiːkwəlz ðə sˈʌm, ˌoʊvɚ dʒˈeɪ ˌʌp tʊ ˈaɪ, ʌv dˈʌbəljˌuː sˈʌb ˈaɪ dʒˈeɪ tˈaɪmz vˈiː sˈʌb dʒˈeɪ./

> As the text grows, the keys and values are kept in a cache. The memory is a list that grows with the context.

/æz ðə tˈɛkst ɡɹˈoʊz, ðə kˈiːz ænd vˈæljuːz ɑːɹ kˈɛpt ɪn ɐ kˈæʃ. ðə mˈɛmɚɹi ɪz ɐ lˈɪst ðæt ɡɹˈoʊz wɪððə kˈɑːntɛkst./

> Position enters through rotary encoding: each two-dimensional slice of the query and the key is rotated by an angle proportional to its position.

/pəzˈɪʃən ˈɛntɚz θɹuː ɹˈoʊɾɚɹi ɛŋkˈoʊdɪŋ: ˈiːtʃ tˈuːdᵻmˈɛnʃənəl slˈaɪs ʌvðə kwˈiəɹi ænd ðə kˈiː ɪz ɹoʊtˈeɪɾᵻd baɪ ɐn ˈæŋɡəl pɹəpˈɔːɹʃənəl tʊ ɪts pəzˈɪʃən./

> R sub i is the rotation for position i. R sub i q, dot R sub j k, equals q dot R sub j minus i, k. Only the offset, j minus i, survives.

/ˈɑːɹ sˈʌb ˈaɪ ɪz ðə ɹoʊtˈeɪʃən fɔːɹ pəzˈɪʃən ˈaɪ. ˈɑːɹ sˈʌb ˈaɪ kjˈuː, dˈɑːt ˈɑːɹ sˈʌb dʒˈeɪ kˈeɪ, ˈiːkwəlz kjˈuː dˈɑːt ˈɑːɹ sˈʌb dʒˈeɪ mˈaɪnəs ˈaɪ, kˈeɪ. ˈoʊnli ðɪ ˈɔfsɛt, dʒˈeɪ mˈaɪnəs ˈaɪ, sɚvˈaɪvz./

> Keep that identity in mind. It is a statement about transport, and we will come back to it.

/kˈiːp ðæt aɪdˈɛntᵻɾi ɪn mˈaɪnd. ɪɾ ɪz ɐ stˈeɪtmənt ɐbˌaʊt tɹˈænspɔːɹt, ænd wiː wɪl kˈʌm bˈæk tʊ ɪt./
