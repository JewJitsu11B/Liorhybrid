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

## Chapter7

> In attention, the nonlinearity is soft max: each weight, w i j, is e to the power of its score, s i j, divided by the sum, over j prime across the row, of e to the s i j prime. It works, but it is a choice: sigmoid, rel you, and linear attention are all in use.

/ɪn ɐtˈɛnʃən, ðə nˌɑːnlɪniˈæɹᵻɾi ɪz sˈɔft mˈæks: ˈiːtʃ wˈeɪt, dˈʌbəljˌuː ˈaɪ dʒˈeɪ, ɪz ˈiː tə ðə pˈaʊɚɹ ʌv ɪts skˈɔːɹ, ˈɛs ˈaɪ dʒˈeɪ, dᵻvˈaɪdᵻd baɪ ðə sˈʌm, ˌoʊvɚ dʒˈeɪ pɹˈaɪm əkɹˌɑːs ðə ɹˈoʊ, ʌv ˈiː tə ðɪ ˈɛs ˈaɪ dʒˈeɪ pɹˈaɪm. ɪt wˈɜːks, bˌʌt ɪɾ ɪz ɐ tʃˈɔɪs: sˈɪɡmɔɪd, ɹˈɛl juː, ænd lˈɪniɚ ɐtˈɛnʃən ɑːɹ ˈɔːl ɪn jˈuːs./

> Here it is forced. Let the group K, S L two C times U two, act on the carrier, J, by G times J times U dagger, and on a Hermitian matrix, X, by G times X times G dagger. The linear maps from carriers to Hermitian matrices that respect this action: there are none, only zero. The quadratic ones form a single line: every one is a multiple of c of J, equals J times J dagger, the carrier times its own conjugate transpose. That is the closure.

/hˈɪɹ ɪɾ ɪz fˈɔːɹst. lˈɛt ðə ɡɹˈuːp kˈeɪ, ˈɛs ˈɛl tˈuː sˈiː tˈaɪmz jˈuː tˈuː, ˈækt ɔnðə kˈæɹiɚ, dʒˈeɪ, baɪ dʒˈiː tˈaɪmz dʒˈeɪ tˈaɪmz jˈuː dˈæɡɚ, ænd ˈɔn ɐ hɚmˈɪʃən mˈeɪtɹɪks, ˈɛks, baɪ dʒˈiː tˈaɪmz ˈɛks tˈaɪmz dʒˈiː dˈæɡɚ. ðə lˈɪniɚ mˈæps fɹʌm kˈæɹiɚz tuː hɚmˈɪʃən mˈeɪtɹɪsˌiːz ðæt ɹᵻspˈɛkt ðɪs ˈækʃən: ðɛɹˌɑːɹ nˈʌn, ˈoʊnli zˈiəɹoʊ. ðə kwɑːdɹˈæɾɪk wˈʌnz fˈɔːɹm ɐ sˈɪŋɡəl lˈaɪn: ˈɛvɹi wˈʌn ɪz ɐ mˌʌltɪpəl ʌv sˈiː ʌv dʒˈeɪ, ˈiːkwəlz dʒˈeɪ tˈaɪmz dʒˈeɪ dˈæɡɚ, ðə kˈæɹiɚ tˈaɪmz ɪts ˈoʊn kˈɑːndʒuːɡˌeɪt tɹænspˈoʊz. ðæt ɪz ðə klˈoʊʒɚ./

> From the closure come three readouts: Born from its trace, Lorentz from its determinant, and Killing from kappa, the trace of ad times ad: the Lie bracket applied twice.

/fɹʌmðə klˈoʊʒɚ kˈʌm θɹˈiː ɹˈiːdaʊts: bˈɔːɹn fɹʌm ɪts tɹˈeɪs, lˈɔːɹɛnts fɹʌm ɪts dɪtˈɜːmɪnənt, ænd kˈɪlɪŋ fɹʌm kˈæpə, ðə tɹˈeɪs ʌv ˈæd tˈaɪmz ˈæd: ðə lˈiː bɹˈækɪt ɐplˈaɪd twˈaɪs./

> Real convex scores obey the classical bound of two in the C H S H test. The joint closure of two carriers reaches two times the square root of two.

/ɹˈiːəl kɑːnvˈɛks skˈɔːɹz oʊbˈeɪ ðə klˈæsɪkəl bˈaʊnd ʌv tˈuː ɪnðə sˈiː ˈeɪtʃ ˈɛs ˈeɪtʃ tˈɛst. ðə dʒˈɔɪnt klˈoʊʒɚɹ ʌv tˈuː kˈæɹiɚz ɹˈiːtʃᵻz tˈuː tˈaɪmz ðə skwˈɛɹ ɹˈuːt ʌv tˈuː./

> So, once more: dot-product attention is the scalar part of a product, read by one fixed observer, transported flatly along a line, and mixed with real weights.

/sˈoʊ, wˈʌns mˈɔːɹ: dˈɑːtpɹˈɑːdʌkt ɐtˈɛnʃən ɪz ðə skˈeɪlɚ pˈɑːɹt əvə pɹˈɑːdʌkt, ɹˈɛd baɪ wˈʌn fˈɪkst əbzˈɜːvɚ, tɹænspˈɔːɹɾᵻd flˈætli ɐlˈɔŋ ɐ lˈaɪn, ænd mˈɪkst wɪð ɹˈiːəl wˈeɪts./

> Lift each restriction, and what is left is a field: a causal past, a curved non-abelian transport, an indefinite form with a light cone, and readouts the algebra forces.

/lˈɪft ˈiːtʃ ɹᵻstɹˈɪkʃən, ænd wʌt ɪz lˈɛft ɪz ɐ fˈiːld: ɐ kˈɔːzəl pˈæst, ɐ kˈɜːvd nˌɑːnəbˈiːliən tɹˈænspɔːɹt, ɐn ɪndˈɛfɪnət fˈɔːɹm wɪð ɐ lˈaɪt kˈoʊn, ænd ɹˈiːdaʊts ðɪ ˈældʒᵻbɹə fˈɔːɹsᵻz./
