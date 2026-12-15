import numpy as np

def evaluate_sequence(sequence: list) -> float:
    """
    Evaluates a sequence of coefficients with enhanced security checks.
    Returns np.inf if the input is invalid.
    """
    if not isinstance(sequence, list):
        return np.inf
    if not sequence:
        return np.inf
    for x in sequence:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return np.inf
        if np.isnan(x) or np.isinf(x):
            return np.inf
    sequence = [float(x) for x in sequence]
    sequence = [max(0, x) for x in sequence]
    sequence = [min(1000.0, x) for x in sequence]
    n = len(sequence)
    b_sequence = np.convolve(sequence, sequence)
    max_b = max(b_sequence)
    sum_a = np.sum(sequence)
    if sum_a < 0.01:
        return np.inf
    return float(2 * n * max_b / (sum_a**2))


height_sequence_1 = np.array([27.764426598601148, 13.882215035590137, 0.647550906322433, 1.772319969315151, 0.0, 3.0402693782936697e-07, 0.0, 0.0, 5.973429780283166, 4.14836442066921, 3.2165979391288415, 6.442703068531787, 3.7510422080440384, 2.4001512889260463, 0.7546626081395857, 0.47995125108714937, 1.2236393488771693, 4.3711901180243675, 5.4569119354464535, 7.930266363061642, 7.554802756197749, 2.449305822608008, 1.357497156278135, 3.523177226670719, 2.046251993700877, 0.7329870346737783, 4.568550960473076, 5.730678518963439, 4.875110025701773, 2.2059955334301855, 5.071532641608395, 5.921104055830989, 4.631668543276717, 2.257586268340772, 2.4716457838069417, 2.928734591751055, 4.810816511189402, 3.8501287194403484, 0.0, 3.3343864961687424, 1.197203939423195, 5.8150354913558235, 1.2247484982812358, 6.560675740016341, 0.0, 0.7529727412526318, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.012809861561977207, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0049513732828726995, 0.2275873160586659, 1.0339448149222379, 0.48897770844594024, 0.00035442353042338233, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.08015194877911029, 0.3555703763273213, 1.1398496067527009, 0.5366133903089216, 0.3643183957422515, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4840835959542575, 0.20501157330207875, 0.036079222469888345, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.2331229779463078, 0.29905518643879964, 0.5313966873854619, 0.0, 0.04083557886525232, 0.0, 0.0, 0.0, 0.5242187593950084, 0.9486699208974888, 0.9015835428322438, 0.9232742598539939, 0.04912992596465125, 0.4133313096618035, 0.020038729040276326, 0.01688377617776203, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1483865259761718, 0.0, 0.7883794712705426, 0.786371215510386, 0.016570004659848713, 0.6624872684599078, 2.579439896554762, 0.1512971625940893, 0.226681556065905, 1.1864181727725727, 2.0075948952296145, 1.715311425825785, 0.4062371103922965, 1.3931646883925628, 0.0, 0.8427142715210217, 0.0, 0.0, 0.0, 0.0, 0.07123703113820806, 0.041518271333981636, 0.0842569874664702, 0.0, 0.0, 0.0, 0.0, 0.0, 2.8947718266518666e-05, 0.0, 0.6411792166014745, 0.21944052994183622, 0.8452624656361941, 1.857712455428799, 1.0423724409846704, 0.3701184777821291, 2.542279977786033, 2.8816380585209367, 1.1358971171888834, 0.1581799236508401, 0.5261313440049709, 0.6606059350614495, 0.34837376485305777, 0.3666733717098745, 0.19763281178817432, 0.17396260247571194, 0.0, 0.6024447583417183, 0.10064645959573498, 0.0, 0.0, 0.0, 0.14026894886894078, 0.0, 0.4342219764640491, 0.7002816793922584, 1.3217100575769354, 0.6762434855331757, 0.0, 2.874568518278743e-07, 0.4426888853468946, 0.42180217567559253, 1.201456931662098, 2.562246447577895, 2.36385608237915, 2.2847079977737264, 1.270082091625914, 0.6956985084619299, 2.247072555192503, 0.438526596947742, 0.44809512894514864, 1.8371147491393593, 3.237150201572079, 4.783292051233304, 0.0, 0.0, 0.0, 0.0, 0.6062391934229667, 0.009711385912312562, 0.14454366722131043, 0.0, 0.1324336987345712, 2.1958433661162085, 0.4329230467261652, 2.5170593338991276, 3.600728369317131, 1.4917073101898923, 0.0, 0.2389730560086742, 0.013745652808339191, 0.0, 0.0, 0.0, 0.03023263758554407, 0.0, 0.0, 0.23745648771839048, 0.0, 0.9225469749614267, 0.6156564584531883, 0.47357083496981933, 1.4021035736936465, 0.6659503644353426, 2.743548887810072, 2.653046771463274, 1.1601662806702533, 0.19845253930559137, 0.0004567214339943655, 0.08802199380063175, 0.0013871205929609407, 7.914238514532621e-09, 0.0006217778447024124, 0.20332045809401336, 0.4509725203603445, 0.3844392960264937, 1.9081103800396932, 1.9654460599276162, 0.8330523356428666, 2.2549606279049965, 0.5624756333842882, 0.5011504935947212, 0.9426793944098024, 0.5653755818501404, 0.46422226199370814, 0.5058173742423477, 1.7740387474593848, 0.8449186936271721, 2.544764132415109, 4.442345647940336, 0.8428358253512936, 0.0, 0.0, 0.0, 0.31046660399731124, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4621380070857997, 0.0, 1.2611042281139324, 0.17843893346736425, 1.1959487672022735, 3.2493922673981337, 1.306626574875822, 0.6177041054932391, 1.266248464211229, 0.0, 0.0, 0.5136912588423335, 0.17544417092189524, 1.1277573842859014, 0.10323942227075458, 0.846799916965444, 1.3199586034367348, 0.0036924153223500665, 0.0, 0.18034902418172416, 0.5297297781639893, 1.3292282539751015, 2.050443206473743, 0.39799160800708694, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.30174564960181116, 0.0, 1.1041045633325979, 0.0763039759038185, 0.4704856287487373, 0.764016294328347, 0.580578780831021, 1.4605116153923277, 2.6171276454401093, 2.376751428050363, 1.878904677113251, 1.646946510893432, 1.987847306624019, 1.9213964616662, 2.051935143843632, 2.502801376288755, 3.5890654043958796, 4.4518278746366065, 2.1890563679912423, 3.313967490383197, 1.9479891727432908, 2.574709997058316, 1.8385289312019666, 2.7634055723665187, 3.67200752052583, 2.7279289888756195, 2.2850892393720414, 3.130382156697902, 3.1977704334864647, 0.3744487088082274, 1.1448590467298028, 1.3226327445546018, 1.2755523723402948, 0.9846811214965376, 1.1089563331377954, 2.3228732385618596, 2.472937801832999, 2.974383648307984, 2.1720766183249403, 3.200099847423845, 2.3039824327452383, 2.8825772844409867, 2.577411813126727, 1.8291823875870414, 2.4069311149399115, 1.9026073785588717, 2.320369095568213, 1.4002262218256503, 2.2997076141532427, 2.19219961949063, 1.7696791984643572, 1.7361965660039174, 1.9649092140393485, 1.7777843527874035, 1.5010232948957336, 1.6209932202098607, 1.7468323544406577, 1.9431703896002055, 1.3740416332222811, 1.9240536980047105, 0.5801334716492115, 0.0, 0.5685795379561994, 0.0, 0.0, 0.0, 0.05330247016625271, 0.0, 0.0, 0.0, 0.0, 0.862459155463039, 1.0780219217257032, 1.826993859269351, 0.7405267345063193, 0.7899294916019586, 2.3397709975329524, 1.14581529174719, 2.8326177305384546, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.039672731830190565, 2.4948680510688437, 1.5026540030049735, 0.8477912308069528, 0.0, 0.0, 0.18460612180553712, 0.020990662133241796, 0.5069865598885676, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0006776270685868065, 0.0, 0.0, 0.8601347016368908, 1.1566822668660015e-06, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.006921842963169623, 0.5169958136258981, 0.5394418217309059, 0.1364620923305868, 0.8012914651581721, 0.7833787151977999, 0.00011777529513040734, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.11103471513174715, 0.0, 0.0, 0.0, 0.0, 0.0, 0.35923232327916893, 0.06604423346996252, 0.1173956213307853, 0.0, 0.14291195769527404, 0.005660768987949796, 0.0, 0.16040811352956877, 0.6242772461456901, 0.42934833033242237, 0.3237605848151098, 0.3733084102861151, 0.7340685327249663, 0.330092339709769, 0.4569875277094874, 0.23205385983871368, 0.519801590466796, 0.2312881116915708, 0.38185017438300045, 0.6778751554782485, 0.8784042491479569, 0.33458126848426134, 0.49282798466660616, 0.8747290561060969, 0.5217473620982557, 0.7710887961417818, 0.0, 1.3432892837989936, 1.0186260711071864, 1.5223212024134303, 0.9635437803618311, 1.3507504103228447, 0.6195625554727461, 1.1790951105591043, 1.438585024675823, 1.6851917402427192, 2.4391070888359025, 1.7543367466177926, 2.54443799624517, 2.4453226937444827, 2.0560892976044225, 2.6762707336167697, 2.352999392113864, 2.1991401211394863, 2.995057135151869, 3.3695133792365337, 3.2615709213696187, 4.111772538969272, 3.231680362075855, 3.2667630503570133, 3.0435662184733907, 2.9038405026980976, 2.2918004014586795, 2.7285454102772544, 1.522889888087451, 1.8113727888174773, 1.2140631827561081, 1.5432359547262957, 0.8946312796759728, 1.5581494637847149, 0.043711521351887675, 1.6195378185038125, 1.5991657854787735, 1.4152733439842446, 1.27182702676024, 0.7801876775717441, 0.2321118068213982, 1.2339288552717866, 1.0836612659397655, 0.6196168190927224, 0.4556767477525128, 1.066374048005526, 0.7305918972420965, 0.9732269373230754, 0.8493270668853792, 1.1926394158049816, 1.1347080494064243, 0.8950949366127249, 0.6909976465287674, 0.922475880148471, 1.0771897016072811, 0.9653107133942648, 1.404154287467911, 1.333675858515824, 1.5503192908780674, 1.3777946375443253, 1.902582691627856, 1.4650426800252823, 1.8482304539813839, 2.1377712427566005, 1.8159776773179608, 2.2284039873467676, 2.064808951612875, 2.295116538865324, 1.6535127583607354, 0.03031501903726471, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.9740503268767944, 3.371575025757106, 3.1677307850650647, 3.1731620403067766, 2.954068301129468, 2.4156822308303085, 2.5041368493770437, 0.9243441732957515, 1.9427658563226762, 2.57312094919106, 2.0984137089672488, 2.0886923178018333, 1.5564879782267294, 1.5935443516187964, 1.899438746151077, 2.1810104843928766, 1.6581061379550752, 1.250548225292523, 1.472042578321472, 1.1634262562831599, 0.6155828185727259, 0.8826486519464367, 1.4037564445320563, 1.3409116742509226, 1.8320167339203686, 1.9543627298412487, 2.209143070036307, 1.9560395093953988, 1.4925332985671014, 1.407006215789339, 1.5070290441413905, 1.6808492038230223, 1.3778699624277628, 1.4133581835278466, 1.7383820730356647, 1.2369223215078369, 1.181841636486429, 0.8685778370506612, 0.9794668236220265, 0.8743641112772511, 1.0731219713611193, 0.47093220194234714, 0.41230504421567005, 0.0, 0.3159109246262904, 0.0, 0.10586121375810549, 0.0, 0.0, 0.070079625683393, 2.7750775212217644, 1.496687018563371, 2.480757932917607, 2.169392247570311, 2.628070594748977, 2.819248622402331, 2.954595507328822, 2.8539867967205144, 2.445221605369384, 3.0298284071126487, 2.7729958619660633, 2.4856296021992494, 2.9258839002181873, 2.3882267049646018, 2.5270916429366483, 2.1596900498835594, 2.2074645891325995, 1.6877680755317694, 1.9026269911964329, 1.1442378724908926, 0.6253033194348416, 1.298660208123776, 1.0399742341616514, 1.0866823174934772, 1.0859433478590437, 1.5595567097868759, 1.9631745524184696, 1.7900713990340642, 2.1030081711033644, 1.8535949478445009, 1.8047114801261777, 1.9197532133576047, 1.4085861431282936, 1.3475021150345419, 1.5893279062200472, 0.8628289921071227, 1.1840766217250913, 0.8227409152721216, 1.2800040846312029, 0.7453835492379285, 0.9390061042182203, 0.2943826466064561, 0.8113352603516767, 0.1314897916705931, 0.9774659645408915, 0.575050390654186, 0.9434346110343722, 0.8640303238736518, 1.0618951399197578, 1.1579895924676062, 1.6490698995990687, 1.9746847230762712, 1.8173110319840267, 2.1859212918017437, 2.4199031800288204, 2.095316390647749, 2.167433434052451, 2.1093131848435545, 2.837825751434493, 2.482394245583734, 2.8536471473881577, 2.3965528041712587, 2.923669872783654, 2.7900143541383917, 2.7370559005725754, 2.97842089106253, 2.3528734374260662, 2.5632294257255985, 2.1682801629257655, 1.934605981657808, 1.6989020425229333, 1.9046436454540214, 1.7910463451721943, 1.607774062944174, 1.5267810149082797, 1.8205430765116302, 1.4261314360841346, 1.1824528836847779, 1.1585116396588304, 0.7928750664620965, 0.9432756464424035, 0.22657857569580872, 0.7673666051304064, 0.00817314297038901, 0.5920494058360208, 0.0, 0.5101589090919636, 0.26697881464208967, 0.6037830740120086, 0.5081430202798751, 0.6710020250632013, 0.7368419680066799, 0.8037729035287375, 0.6553637054683439, 0.6435374831860075, 0.5493289722748992, 0.8917762918259535, 0.6543111040828619, 0.944011192447798, 0.8401534236652028, 1.0999263749657602, 0.9496808797128992, 1.4235205028325042, 1.3940651984207053, 1.7343114514206568, 1.9150931089375112, 1.7509519476045117, 2.0406276352418335, 1.8553429455050503, 2.0705231142302916, 2.028876128428478, 1.921740602477126, 1.7045809862578067, 1.9784495041105827, 1.6398029297411882, 1.9646042436506377, 1.6891995668057507, 1.7265460616859218, 1.366961069692409, 1.6542447580931483, 1.8703211510320301, 1.7366691301286337, 1.9311178580694197, 1.4957019746601075, 1.8950764506239846, 1.2568162147617625, 1.505784658635561, 1.015045292071297, 1.2585847110117394, 0.49226065670933566, 0.9153309359731877, 0.6666299928934059, 0.7642997503209054, 0.4380123712299428, 0.8071664381891505, 0.7189902554849931, 0.7252686806719169, 0.7223994221694997, 0.8130867674157285, 0.49179359803448164, 0.8463539962248062, 0.7439209554016456, 1.1290098649360851, 0.7594151560715454, 1.2446645415741788, 0.8628449851514157, 1.247947933897272, 1.1810478631212777, 1.4623240519491856, 1.7201440642958685, 1.4463194972520743, 1.82130833699582, 1.6478240992449096, 1.9836905001021985, 1.768207299996492, 2.341599335031242, 1.9871085778665818, 2.4022721999164185, 2.1830272996117923, 2.3924260154950607, 2.4037793814655175, 2.225147898001899, 2.341373329438066, 2.1160568223460188, 2.1697612903142587, 1.7683402958580963, 1.8084827199524272, 1.5143313316995017, 1.621366517240898, 1.4636510138821646, 1.5758040945105125, 1.3716606809713543, 1.3523623658403798, 1.2113286180269063, 1.130935527989857, 1.1206534705093052, 1.0630772784108922, 0.8006454489294327, 0.9946303781081307, 0.5616636302306816, 0.8382162527145891, 0.2120954948259223, 1.0034610793232375, 0.18295594434409543, 0.8486276709082303, 0.19668018976520074, 0.6869105596971334, 0.28055998908388835, 0.5515388426994423, 0.42506676097842727, 0.4186742057204643, 0.524356514020539, 0.373386172712486, 0.6043913975465814, 0.4761219315212785, 0.7258429615407457, 0.5290369824234634, 1.1343924121663318, 1.0313952122069954, 1.4548536814088884, 1.3653881940361534, 1.4618978674649834, 1.7278028238839724, 1.8824930616729412, 2.3036765256390996, 2.2184460871748257, 2.5885128473822956, 2.33827773235174, 2.968245488972672, 2.7246195995449214, 3.0711896262313254, 2.7762287217307735, 2.759530354149457, 2.745265459535396, 2.419333696210142, 2.3445960328908817, 1.930713130968757, 1.577097497340908, 1.5053092259544065, 1.254844861702005, 1.4831803949781934, 0.6837499373918441, 1.394719244812884, 0.21592215948864063, 1.181677333478104, 0.0, 0.8614989237961914, 0.03698649055971033, 0.5933162736974978, 0.0, 0.023397832474596463, 0.0, 0.0, 0.0, 0.0063228591244248135, 0.3495464307731091, 0.34561400969064754, 0.4445347329719156, 0.3239794203976843, 0.15260136114711945, 0.036567554975298774, 0.007656326448028078, 0.0, 0.0, 0.16078801528804154, 0.22151560489900016, 0.08325780745467305, 0.29559097068420265, 0.7443640468141749, 0.6624220374417371, 1.1562722615939356, 1.167483164382259, 1.3810390541325552, 1.3334921945079863, 1.409410641734751, 1.628249987802498, 2.0457622634961896, 2.844403955354471, 2.8427094715355463, 3.3888886450135995, 3.645532233350864, 3.470101678354902, 3.446959328116899, 3.022256999874856, 3.3853155133598234, 2.256487323046546, 3.0805970364655058])

# ---- model code below ----
# -*- coding: utf-8 -*-
"""
A multi‑phase optimizer for the “low‑autoconvolution” step function problem.

Strategy
========
1️⃣  Systematic scan of many analytic families:
    – classic windows (hann, hamming, …) and their *inverted* counterparts.
    – symmetric Beta(α,α) densities (α<1 give the desired “U‑shape”).
    – a sum of two edge‑centered Gaussians.
    The best candidate from this cheap scan is kept.

2️⃣  Random‑restart L‑BFGS runs.
    Random seeds now also include the new families (log‑normal,
    power‑law, Tukey, Beta, edge‑Gaussian, inverted windows).

3️⃣  Intensification:
    – repeatedly *upsample* the current best shape (linear interpolation)
      to higher resolution (2×, 4× …) while staying ≤ MAX_POINTS.
    – after each up‑sampling a short fine‑grained L‑BFGS polish is applied.
    – occasional random perturbations keep the search from stagnating.

4️⃣  A cheap exact hill‑climbing (block scaling / neighbour mass transfer)
    works directly on the true – not smoothed – score.

5️⃣  Final polish with any time that may be left.

All heavy work uses an FFT‑based smooth surrogate of the max‑convolution
via a log‑sum‑exp, which gives cheap gradients for L‑BFGS.  The exact
score is computed only for bookkeeping.  The code respects the 1000 s
wall‑clock budget and the length/height limits of the grader.
"""

import time
import numpy as np
from scipy.optimize import Bounds, minimize
from scipy.fft import rfft, irfft, next_fast_len
from scipy.special import i0  # Kaiser window
from math import log, exp

# ----------------------------------------------------------------------
# Global limits (must not be changed by the optimiser)
MAX_POINTS = 600_000          # maximal allowed length of the sequence
BUDGET_SECONDS = 1000.0       # default total wall‑clock time

# ----------------------------------------------------------------------
class SearchDeadline(RuntimeError):
    """Raised when the optimisation time‑budget is exceeded."""
    pass


# ----------------------------------------------------------------------
def _normalise(heights: np.ndarray) -> np.ndarray:
    """Clip to non‑negative, scale to unit mean, and flatten to 1‑D."""
    h = np.maximum(heights, 0.0).astype(np.float64)
    if h.ndim != 1 or h.size == 0 or not np.isfinite(h).all():
        h = np.ones(128, dtype=np.float64)
    if h.mean() == 0.0:
        h = np.ones_like(h)
    return h / h.mean()          # now mean == 1  →  sum == len(h)


def _fast_score(h: np.ndarray) -> float:
    """Exact evaluation of ``evaluate_sequence`` for a normalised vector."""
    n = h.size
    nfft = next_fast_len(2 * n - 1)
    H = rfft(h, nfft)
    conv = irfft(H * H, nfft)[: 2 * n - 1]
    return float(2.0 * n * conv.max() / np.sum(h) ** 2)


# ----------------------------------------------------------------------
def _smooth_objective(x, ctx):
    """
    Smooth surrogate of  ``max(conv)``  via log‑sum‑exp and its gradient.
    ``ctx`` carries deadline, temperature, FFT size and best‑so‑far data.
    """
    if time.monotonic() >= ctx["deadline"]:
        raise SearchDeadline

    a = np.asarray(x, dtype=np.float64)
    mass = a.sum()
    if mass <= 1e-100:                 # avoid division by zero
        return 1e10, -np.ones_like(a)

    n = a.size
    H = rfft(a, ctx["nfft"])
    conv = irfft(H * H, ctx["nfft"])[: 2 * n - 1]

    scale = 2.0 * n / mass ** 2
    ratios = scale * conv
    peak = float(ratios.max())

    # Store global best seen in this polishing run
    if peak < ctx["best_score"]:
        ctx["best_score"], ctx["best_vec"] = peak, a.copy()

    # ----- smooth max (log‑sum‑exp) ------------------------------------
    T = ctx["temp"]
    w = np.exp((ratios - peak) / T)         # unnormalised soft‑max
    w_sum = float(w.sum())
    w /= w_sum                               # now sum(w) = 1

    loss = peak + T * np.log(w_sum)          # smooth approximation of max

    # ----- gradient ----------------------------------------------------
    corr = irfft(rfft(w, ctx["nfft"]) * H.conj(),
                 ctx["nfft"])[:n]
    grad = 2.0 * scale * corr - 2.0 * np.dot(w, ratios) / mass
    return float(loss), grad


# ----------------------------------------------------------------------
def _polish(vec: np.ndarray, deadline: float, fine: bool) -> tuple[np.ndarray, float]:
    """
    Temperature‑annealed L‑BFGS on ``vec``.  ``fine`` uses a denser temperature
    schedule with smaller final values.
    Returns the best vector ever recorded together with its exact score.
    """
    x = _normalise(vec)
    n = x.size
    ctx = {
        "deadline": deadline,
        "nfft": next_fast_len(2 * n - 1),
        "best_score": float("inf"),
        "best_vec": x.copy(),
    }

    # ---- temperature schedule -----------------------------------------
    if fine:
        temps = [
            0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002,
            0.001, 5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5,
            5e-6, 2e-6, 1e-6, 5e-7, 2e-7, 1e-7,
        ]
    else:
        temps = [
            0.2, 0.1, 0.05, 0.02, 0.01, 0.005,
            0.002, 0.001, 5e-4, 2e-4, 1e-4,
            5e-5, 2e-5, 1e-5,
        ]

    try:
        for T in temps:
            ctx["temp"] = T
            res = minimize(
                _smooth_objective,
                x,
                args=(ctx,),
                jac=True,
                method="L-BFGS-B",
                bounds=Bounds(0.0, np.inf),
                options=dict(maxiter=800, ftol=1e-16, gtol=1e-12,
                             maxcor=15, maxls=30),
            )
            if not np.isfinite(res.x).all():
                break
            x = res.x
            # keep the scale‑free property (mean == 1)
            if x.mean() > 0.0:
                x = x / x.mean()
    except SearchDeadline:
        pass

    return _normalise(ctx["best_vec"]), ctx["best_score"]


# ----------------------------------------------------------------------
#  ---- Analytic windows (unimodal) ------------------------------------
def _window_hann(n: int) -> np.ndarray:
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / (n - 1))
    return _normalise(w)


def _window_hamming(n: int) -> np.ndarray:
    w = 0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(n) / (n - 1))
    return _normalise(w)


def _window_blackman(n: int) -> np.ndarray:
    a0, a1, a2 = 0.42, 0.5, 0.08
    i = np.arange(n)
    w = (a0
         - a1 * np.cos(2.0 * np.pi * i / (n - 1))
         + a2 * np.cos(4.0 * np.pi * i / (n - 1)))
    return _normalise(w)


def _window_kaiser(n: int, beta: float) -> np.ndarray:
    i = np.arange(n) - (n - 1) / 2.0
    alpha = (n - 1) / 2.0
    w = i0(beta * np.sqrt(1 - (i / alpha) ** 2))
    w /= w.max()
    return _normalise(w)


def _window_tukey(n: int, alpha: float) -> np.ndarray:
    if alpha <= 0:
        return _normalise(np.ones(n))
    if alpha >= 1:
        return _window_hann(n)

    w = np.ones(n)
    taper = int(np.floor(alpha * (n - 1) / 2.0))
    n_range = np.arange(taper)
    factor = 0.5 * (1 + np.cos(np.pi * (-1 + 2.0 * n_range / (alpha * (n - 1)))))
    w[:taper] = factor
    w[-taper:] = factor[::-1]
    return _normalise(w)


def _window_gaussian(n: int, sigma: float) -> np.ndarray:
    i = np.arange(n) - (n - 1) / 2.0
    w = np.exp(-0.5 * (i / (sigma * (n - 1) / 2.0)) ** 2)
    return _normalise(w)


# ----------------------------------------------------------------------
#  ---- Additional families -------------------------------------------
def _window_inverted(base_func, n: int, param) -> np.ndarray:
    """Return 1 - base_window (still non‑negative) and normalised."""
    w = base_func(n) if param is None else base_func(n, param)
    inv = 1.0 - w
    return _normalise(inv)


def _beta_shape(alpha: float, n: int) -> np.ndarray:
    """Symmetric Beta(α,α) density on [0,1] (α<1 gives a U‑shape)."""
    x = (np.arange(n) + 0.5) / n          # mid‑points, avoid exact 0/1
    eps = 1e-12
    x = np.clip(x, eps, 1 - eps)
    w = np.exp((alpha - 1) * np.log(x) + (alpha - 1) * np.log(1 - x))
    # numerically extreme α → huge values – clip before normalising
    w = np.clip(w, 0, 1e20)
    return _normalise(w)


def _edge_gaussian_mix(n: int, sigma: float, offset: float) -> np.ndarray:
    """Two Gaussians centred near the two ends of the interval."""
    i = np.arange(n)
    pos_left = offset * (n - 1)
    pos_right = (1 - offset) * (n - 1)
    g1 = np.exp(-0.5 * ((i - pos_left) / sigma) ** 2)
    g2 = np.exp(-0.5 * ((i - pos_right) / sigma) ** 2)
    w = g1 + g2
    return _normalise(w)


# ----------------------------------------------------------------------
def _make_window(name: str, n: int, param):
    """Factory returning a normalised window of the requested type."""
    if name == "hann":
        return _window_hann(n)
    if name == "hamming":
        return _window_hamming(n)
    if name == "blackman":
        return _window_blackman(n)
    if name == "kaiser":
        return _window_kaiser(n, param)
    if name == "tukey":
        return _window_tukey(n, param)
    if name == "gaussian":
        return _window_gaussian(n, param)
    raise ValueError(f"unknown window {name!r}")


def _make_inverted(name: str, n: int, param):
    """Factory returning the inverted version of a named window."""
    func = {
        "hann": _window_hann,
        "hamming": _window_hamming,
        "blackman": _window_blackman,
        "kaiser": _window_kaiser,
        "tukey": _window_tukey,
        "gaussian": _window_gaussian,
    }[name]
    return _window_inverted(func, n, param)


# ----------------------------------------------------------------------
def _random_shape(n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Produce a diverse random initial shape.
    Families: log‑normal, power‑law, Tukey, Beta, edge‑Gaussian,
    inverted windows, plain windows.
    """
    kind = rng.integers(0, 7)
    x = (np.arange(n) + 0.5) / n

    if kind == 0:                         # log‑normal bump
        h = rng.lognormal(0.0, 0.8, n)

    elif kind == 1:                       # power‑law mixture
        p = rng.uniform(0.1, 0.8)
        q = rng.uniform(0.1, 0.8)
        h = x ** (-p)
        h += rng.uniform(0.0, 1.0) * (1.0 - x) ** (-q)
        h *= rng.uniform(0.5, 1.5, n)

    elif kind == 2:                       # Tukey‑type window
        knots = rng.uniform(0.0, 2.0, 10)
        h = np.interp(x,
                      np.linspace(0.0, 1.0, len(knots)),
                      knots)
        h *= rng.uniform(0.6, 1.4, n)

    elif kind == 3:                       # symmetric Beta (U‑shape or normal)
        alpha = rng.choice([0.12, 0.18, 0.25, 0.35, 0.5, 0.75, 1.0])
        h = _beta_shape(alpha, n)

    elif kind == 4:                       # edge‑Gaussian mixture
        sigma = rng.uniform(0.03, 0.12) * n
        offset = rng.uniform(0.02, 0.10)
        h = _edge_gaussian_mix(n, sigma, offset)

    elif kind == 5:                       # inverted classic window
        base = rng.choice(["hann", "hamming", "blackman", "tukey"])
        param = None
        if base == "tukey":
            param = rng.uniform(0.0, 1.0)
        elif base == "kaiser":
            param = rng.uniform(2.0, 12.0)
        h = _make_inverted(base, n, param)

    else:                                 # plain window (unimodal)
        base = rng.choice(["hann", "hamming", "blackman", "tukey", "gaussian", "kaiser"])
        param = None
        if base == "tukey":
            param = rng.uniform(0.0, 1.0)
        elif base == "kaiser":
            param = rng.uniform(2.0, 12.0)
        elif base == "gaussian":
            param = rng.uniform(0.05, 0.5)
        h = _make_window(base, n, param)

    return _normalise(h)


# ----------------------------------------------------------------------
def _perturb(a: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Small local modification: block scaling or neighbour mass transfer."""
    cand = a.copy()
    n = cand.size

    if rng.random() < 0.5:                     # block scaling
        w = rng.integers(1, max(2, n // 8))
        start = rng.integers(0, n - w + 1)
        cand[start:start + w] *= np.exp(rng.normal(0.0, 0.25))
    else:                                      # neighbour transfer
        parity = rng.integers(2)
        left = np.arange(parity, n - 1, 2)
        delta = rng.uniform(-0.15, 0.15, left.size)
        delta *= np.minimum(cand[left], cand[left + 1])
        cand[left] += delta
        cand[left + 1] -= delta

    return _normalise(cand)


# ----------------------------------------------------------------------
def _upsample_linear(vec: np.ndarray, factor: int) -> np.ndarray:
    """Linear interpolation up‑sampling by an integer factor."""
    if factor <= 1:
        return vec.copy()
    n = vec.size
    new_n = n * factor
    old_x = np.linspace(0.0, 1.0, n, endpoint=False)
    new_x = np.linspace(0.0, 1.0, new_n, endpoint=False)
    up = np.interp(new_x, old_x, vec)
    return _normalise(up)


# ----------------------------------------------------------------------
def _hill_climb(best: np.ndarray,
                deadline: float,
                rng: np.random.Generator,
                max_iter: int = 12_000) -> tuple[np.ndarray, float]:
    """
    Very cheap stochastic hill‑climbing that works on the exact score.
    Only accepting improvements.
    """
    best_score = _fast_score(best)
    step = 0.2

    it = 0
    while time.monotonic() < deadline and it < max_iter:
        if rng.random() < 0.5:
            w = rng.integers(1, max(2, best.size // 8))
            start = rng.integers(0, best.size - w + 1)
            cand = best.copy()
            cand[start:start + w] *= np.exp(rng.normal(0.0, step))
        else:
            cand = _perturb(best, rng)

        cand = _normalise(cand)
        sc = _fast_score(cand)

        if sc < best_score:
            best, best_score = cand, sc
            step = min(step * 1.2, 0.5)   # relax a little
        else:
            step *= 0.9                     # become more cautious

        it += 1
    return best, best_score


# ----------------------------------------------------------------------
def propose_candidate(seed: int = 42,
                     budget_s: float = BUDGET_SECONDS,
                     **_unused) -> list[float]:
    """
    Entry point for the grader.
    Returns a list of non‑negative heights (≤ 600 000 entries) that
    minimises the evaluation function within the allotted wall‑clock budget.
    """
    start = time.monotonic()
    deadline = start + max(0.0, float(budget_s))
    rng = np.random.default_rng(seed)

    # --------------------------------------------------------------
    # 0. initialise from a previous solution, if available
    if "height_sequence_1" in globals():
        ini = np.asarray(globals()["height_sequence_1"], dtype=np.float64)
        if ini.ndim == 1 and 1 <= ini.size <= MAX_POINTS:
            best = _normalise(np.clip(ini, 0.0, 1000.0))
        else:
            best = np.ones(128, dtype=np.float64)
    else:
        best = np.ones(128, dtype=np.float64)

    best_score = _fast_score(best)
    print(f"Initial score: {best_score:.12f}", flush=True)

    # --------------------------------------------------------------
    # 1️⃣ systematic exploration of analytic families (≈ 10 % of budget)
    win_phase_deadline = start + 0.10 * (deadline - start)

    # lengths we try – keep them reasonably small for speed
    lengths = [256, 512, 1024]
    # ordinary windows
    window_defs = [
        ("hann", None),
        ("hamming", None),
        ("blackman", None),
        ("kaiser", 5.0), ("kaiser", 12.0), ("kaiser", 20.0),
        ("tukey", 0.0), ("tukey", 0.3), ("tukey", 0.6), ("tukey", 0.9),
        ("gaussian", 0.1), ("gaussian", 0.25), ("gaussian", 0.5),
    ]

    while time.monotonic() < win_phase_deadline:
        n = int(rng.choice(lengths))
        # ---- plain windows ------------------------------------------------
        kind, param = window_defs[rng.integers(len(window_defs))]
        try:
            cand = _make_window(kind, n, param)
        except Exception:
            continue
        sc = _fast_score(cand)
        if sc < best_score:
            best, best_score = cand, sc
            print(f"Window new best n={n} kind={kind} param={param} "
                  f"score={best_score:.12f}", flush=True)

        # ---- inverted windows --------------------------------------------
        try:
            cand_inv = _make_inverted(kind, n, param)
        except Exception:
            continue
        sc = _fast_score(cand_inv)
        if sc < best_score:
            best, best_score = cand_inv, sc
            print(f"Inverted new best n={n} kind={kind} param={param} "
                  f"score={best_score:.12f}", flush=True)

        # ---- short polish (coarse) ---------------------------------------
        # give it a tiny slice of time (max 0.5 s or until phase ends)
        cand_dead = min(win_phase_deadline, time.monotonic() + 0.4)
        cand_pol, cand_pol_score = _polish(cand, cand_dead, fine=False)
        if cand_pol_score < best_score:
            best, best_score = cand_pol, cand_pol_score
            print(f"Polished window best n={len(best)} score={best_score:.12f}",
                  flush=True)

    # --------------------------------------------------------------
    # 2️⃣ cheap random restarts (≈ 30 % of budget)
    rand_phase_deadline = start + 0.40 * (deadline - start)
    attempt = 0
    while time.monotonic() < rand_phase_deadline:
        n = int(rng.choice([256, 512, 1024]))
        cand = _random_shape(n, rng)

        # allocate a small slice for polishing – the slice grows with the
        # remaining budget but stays under a couple of seconds.
        slice_len = max(0.3,
                       min(2.0,
                           (deadline - start) / 30.0))
        cand_dead = min(rand_phase_deadline,
                        time.monotonic() + slice_len)
        cand_pol, cand_pol_score = _polish(cand, cand_dead, fine=False)

        if cand_pol_score < best_score:
            best, best_score = cand_pol, cand_pol_score
            print(f"Random new best attempt {attempt} n={len(best)} "
                  f"score={best_score:.12f}", flush=True)

        attempt += 1

    # --------------------------------------------------------------
    # 3️⃣ intensification – up‑sampling and fine polishing (remaining time)
    stage = 0
    while time.monotonic() + 0.5 < deadline:
        cand = best.copy()

        # Decide whether to up‑sample (every second stage) or perturb
        if stage % 2 == 0 and len(best) * 2 <= MAX_POINTS:
            # up‑sample by factor 2 using linear interpolation
            cand = _upsample_linear(best, 2)
        else:
            cand = _perturb(best, rng)

        # Allocate a polish slice – a balanced share of the remaining time
        remaining = deadline - time.monotonic()
        slice_time = min(remaining / 4.0,
                         max(0.2, min(20.0, remaining / 5.0)))
        cand_dead = time.monotonic() + slice_time

        cand_pol, cand_pol_score = _polish(cand, cand_dead, fine=True)

        if cand_pol_score < best_score - 1e-12:
            best, best_score = cand_pol, cand_pol_score
            elapsed = time.monotonic() - start
            print(f"Intensify stage {stage} n={len(best)} "
                  f"score={best_score:.12f} elapsed={elapsed:.1f}s",
                  flush=True)

        stage += 1

    # --------------------------------------------------------------
    # 4️⃣ final cheap hill‑climbing on the exact score
    try:
        best, best_score = _hill_climb(best, deadline, rng)
        print(f"Hill‑climb finished score={best_score:.12f}", flush=True)
    except Exception as exc:
        print(f"Hill‑climb failed: {exc}", flush=True)

    # --------------------------------------------------------------
    # 5️⃣ final polish with any remaining budget
    try:
        best, best_score = _polish(best, deadline, fine=True)
    except Exception as exc:                     # defensive – should never happen
        print(f"Final polish failed: {exc}", flush=True)

    # --------------------------------------------------------------
    # post‑process: obey limits, clip, and normalise to 0‑1000 range
    best = np.clip(best, 0.0, 1000.0)
    if best.size > MAX_POINTS:
        best = best[:MAX_POINTS]
    if best.max() > 1000.0:
        best *= 1000.0 / best.max()

    print(f"Best final n={len(best)} score={best_score:.12f}", flush=True)
    return best.tolist()