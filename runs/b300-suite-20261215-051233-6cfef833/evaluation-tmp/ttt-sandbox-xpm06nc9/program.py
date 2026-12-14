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


height_sequence_1 = np.array([27.73474574242129, 9.40269933410585, 3.0721688987783544, 1.8077748966158586e-10, 0.15856003476600988, 1.3640766403208218, 4.826886168358942, 3.497198570511598, 1.822740725885456, 8.688393946181385, 6.140816382794982e-07, 0.0, 0.0014162512451323338, 0.06964615233640535, 8.569318945475127, 0.4253135606554045, 0.2951467311855463, 8.93953437797674, 5.917231091405279, 1.9959456868454255, 3.572534887968337, 4.353248936936226, 3.162762180512819, 7.741559102885185, 1.7040786925680957, 4.400467121750462, 7.445636153521557, 4.482127733250584, 2.4606810631591585, 0.0, 2.462610957714812, 5.212890274165527, 0.0, 0.0020660901220707173, 0.7576582388957392, 3.1521021366564987, 8.124494770119922, 4.74313912896245, 7.644857135261321, 5.92468544061689, 2.970938708529203, 1.2420796179635323, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.015196977351184, 2.448653249553063, 6.990264337467432e-05, 0.0, 0.010586236183633456, 0.0, 5.7057050756152325e-05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.394310893199943, 0.04454534133441488, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.012629956958327849, 0.0, 0.1120088732365033, 3.261414023604873, 1.5672028521467714, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1390870267403857, 0.2144493804267241, 0.24160606525959027, 0.09446568351795592, 0.25628655997890215, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0011011502148964467, 0.0, 4.836090660386843e-10, 0.01879420500480724, 6.723892091154673e-08, 0.0, 0.04795336697470727, 0.0, 0.5633016880006195, 0.19959942426573304, 0.8890718787621998, 0.3472743055620799, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5732918293480431, 0.0, 0.07112627126375527, 0.0, 0.0, 0.0026849817435056077, 0.0, 0.3439453273063316, 0.9876674450424194, 0.0, 0.9375865305883121, 0.7163137571035848, 1.037132519538878, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2574308922531822, 0.0, 0.002722160631626782, 0.9741818544755503, 0.0, 1.3118211176173258, 3.502153118156655, 0.721164421331431, 1.813186266670057, 0.21206665725108254, 0.0, 0.0, 0.0, 0.3569239664376113, 1.3485270358559478, 1.7476086256585648, 0.0, 0.0, 0.20574385378569748, 0.5792608439931384, 2.599465472829401, 0.0, 0.26346460382310566, 1.0695644678313816, 1.850454807475738, 0.2068187851597792, 1.885090966805839, 3.3961512154953697, 1.7914726758649313, 0.49135957283840825, 0.6487666393178878, 0.41016964474825784, 1.470430045859812, 2.282813303809685, 3.2883304742555026, 0.04980986569988494, 0.006708060076820912, 0.0, 0.0, 0.0, 3.0838618656486525, 3.735981073217176, 0.0, 0.0, 0.5431408877383973, 0.0, 0.0, 0.329989398214494, 0.20406883015407518, 1.6634401200996378, 0.0, 0.0, 0.0, 0.23541511998689177, 0.9150004654553114, 2.3857869200101685, 3.294789883269566, 0.2520212651787424, 0.0, 0.0, 5.1445018861212154e-08, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6468701612585385, 0.0, 0.05334332624398932, 0.0, 0.11869448489773028, 0.22883867056973553, 2.6879169108713197, 1.3371854299118136, 2.2274748887302853, 1.8842322859089289, 1.4848365402645316, 2.0682867003265635, 1.2565252893897332, 0.0, 0.4586579925308987, 2.2363884187982466, 2.131820226686898, 1.9515020553510904, 1.262346252229955, 1.8751871069561246, 0.7842563734465889, 1.9345255541783415, 1.609354374956503, 2.2359309301770964, 2.4576884587927874, 3.753899675937929, 1.2839060388752577, 0.15835171535752562, 1.8388890940677087, 0.0, 0.08284003956877799, 0.147081520781953, 0.0, 0.0, 0.02525528528409768, 0.4186473935818024, 0.03128023483593635, 0.0, 0.0, 0.3227380226386563, 0.0, 8.051844877159233e-08, 0.2988106369833029, 2.0454872828835633, 2.1482871588598527, 4.404823388786517, 0.09708291948038168, 0.0, 0.03518850947529982, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.06465506411616398, 0.0, 0.0, 0.22159057630894796, 0.0, 0.27863160714088214, 1.8816960035476618, 1.1107698769785737, 0.3469280507587246, 4.0290913342939385, 0.8970649411172388, 3.9421498544928646, 0.052668838562695844, 0.042951941467748195, 1.9095428220080843, 2.283174386949323, 0.7496002408648204, 1.395351653384223, 1.510756445901928, 1.8786928453673302, 3.0507006882228156, 2.4660002515658497, 0.4261267131571991, 2.7804069812285004, 0.0001441097188203149, 0.186163346994056, 1.217530775228829, 2.6535054682444352, 1.2779549666315986, 0.01563766114976233, 0.9741951214216245, 0.6387086742273195, 1.1080550143617556, 1.711049142853866, 1.9865399476380725, 2.353641715306505, 3.3092231958641642, 2.1453184607828124, 2.2965729210584245, 2.4078196001095793, 2.4755947178996927, 2.699469612473369, 2.1413164034586907, 1.3794085506118092, 1.7728657020040852, 1.4354432103451638, 1.9906025315264453, 2.6121794318644085, 1.8683035666298822, 2.104549454282722, 2.1349407342574986, 1.162499451858643, 2.288076285065143, 1.9890731180876997, 1.9123552324834268, 2.725820800639174, 4.180004536085823, 2.608099378958799, 2.8815959918856393, 1.7465926016095454, 1.024253125254209, 2.116662709921956, 2.867318400879234, 2.5042397878403713, 2.33237419318226, 2.0677660525001618, 2.043828620853791, 1.969869985260048, 2.2251986052483197, 2.913041507574564, 2.682527619032833, 1.819508998695421, 1.7543991364649527, 1.5701057901533046, 2.045865724379912, 1.7058592738351492, 1.7792563452443926, 2.214039430691001, 1.0342151020773298, 1.901076437331192, 0.6816444323712751, 0.3874440519327587, 1.3242436939092002, 0.7398921154371743, 0.0, 0.1625517929530607, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.031121782252619478, 0.16139661366085048, 1.5718543127314357, 1.4366078406861382, 0.0, 0.0, 0.09109213096798781, 0.39181137356414053, 0.21287674083971647, 0.04970596239790956, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.00639849139745909, 0.0, 0.314582031191331, 1.4942762857688565, 1.0168809983366136, 1.4318848964035549, 1.0158860371143703, 0.8027399525016151, 0.9272034165761791, 0.4607547071538254, 0.0, 0.003683439814742258, 0.525916992024512, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.07290116319177871, 0.12534658355008266, 0.00684097828364538, 0.0007782992804050915, 0.0, 0.30965631435278895, 0.0, 0.5283668605414371, 0.2513440739749664, 0.7520581960978634, 0.18372479331939942, 0.0, 0.7922851975372326, 0.7095067060376797, 0.7413840056017401, 0.42257158706383163, 0.0, 8.459894751696424e-07, 0.4947614067215207, 0.687520152225762, 1.1380247251348987, 1.5242591515824706, 0.7314359736015047, 0.3783617103388833, 0.5595320253814392, 0.7770242627034061, 1.1786256576727554, 0.3310373713440854, 0.6671354624691188, 0.7959797859669273, 1.8337586714024134, 1.6729205410596077, 0.20481992167260563, 0.9774129398098557, 1.2176614645048818, 0.44705813611092415, 0.2006560574055678, 0.826286784463092, 0.0, 1.0030408347265731, 0.8184130176481135, 0.37453131615890295, 1.6787585278393813, 1.245067557110179, 1.6857679162099986, 1.4598248580100481, 0.9426118050887953, 1.4242218994381004, 1.281725622776255, 1.219120400428969, 1.0962754267220267, 2.322559352155049, 0.0428736766156707, 0.94939939859158, 0.7599919830919706, 1.852925553422294, 2.7375749149771234, 2.370657567631014, 1.6449469700665722, 1.770341388758707, 2.907557675506633, 3.2741596324648676, 2.505005122442815, 1.3268488870409243, 2.980943625750114, 2.0163730977725254, 3.41479520370185, 2.3124997617929766, 3.199038757728929, 2.606476259176249, 2.8436482675984442, 3.4268971316755987, 3.154670908354276, 2.678709367582607, 2.3451192286258147, 2.672612620105233, 1.8331045381015107, 1.6498937067252561, 1.2904077355385888, 1.394987833219826, 1.560604682640013, 1.0311397345309563, 0.7006515523867868, 0.3842968317460523, 1.1783720910390845, 1.072699733573838, 0.4654945160241543, 0.5776679616884952, 1.1689840084866894, 0.6893438761126764, 1.0177334109082516, 0.4087351272527527, 0.6928990731052342, 1.1082002046269297, 0.7537721410313787, 1.0010414037558564, 0.47248300653140574, 0.24176246846482502, 0.5602213941545792, 0.7184886843334068, 1.29393426829514, 1.8271285568964184, 1.2461086949378084, 1.6561147213748184, 1.9722877932608651, 1.8184669022591529, 1.3738544043191105, 1.3321814827400729, 1.9622022079247592, 1.714535119921945, 1.2752012242548119, 1.7107129779192143, 2.0331401978361843, 0.01909441883763292, 0.0, 0.04277813611004697, 0.0, 0.0, 6.111074058274925e-08, 0.0, 0.0, 0.004395440470543621, 0.05785344513846721, 0.8582474706286336, 1.6635111932525468, 0.8455872293611114, 2.8763563701695904, 3.412539222135716, 3.0457758601090927, 2.559663447122881, 3.4313602711850373, 3.0610729560305594, 2.277501703401755, 2.5611619067517326, 3.0001544267969287, 2.210995591069401, 3.0225366178727047, 2.5599289413621475, 2.219278223600144, 2.1967154713809762, 2.049522765947813, 1.9528072745462313, 2.155137254619906, 1.58552859141775, 1.7142092763509085, 1.3309562059138502, 1.5485179605191648, 0.7891695916007128, 0.853790030399423, 1.8771133227151264, 1.4397295118574875, 1.2581802882122213, 1.9061898257967833, 1.0216270151685922, 1.4387701690305081, 1.6491962905293056, 1.9011965451978954, 1.2937795943542685, 1.3807462901491163, 1.5587456496644638, 1.1167686275795061, 0.9448645961845561, 0.7665438351665481, 0.07032703725381131, 0.4106918531370665, 0.062012738391762634, 0.2392454010632499, 0.10384697347420856, 0.8195762381933374, 0.6532568716535007, 1.0880939682810367, 1.0264102169096352, 0.7988514237104454, 1.090765907260238, 1.3474795792114336, 1.293288262132546, 2.1826717535960354, 1.8164990041760338, 2.375554806226702, 2.504812955138678, 2.4162815877780672, 2.8428309852905898, 2.5662095808289824, 3.018834895061296, 2.67015061625202, 2.441462432101385, 2.579316612712712, 1.921855178957267, 1.760276702360263, 1.6582622508931049, 1.35602830369614, 1.5977422654080504, 1.1194416917260261, 1.1017383054793242, 1.3594316956035413, 0.9711480502043054, 1.1371821671337765, 1.1012830230280584, 1.544563098309256, 1.071117306333847, 1.4630707027223562, 1.6774360959858745, 1.8002980807336235, 1.6191521319224642, 1.666239651582238, 1.6976850835789783, 1.5451791704370617, 1.3123145888496042, 1.3701374138880464, 1.458077911916302, 1.8794027192625193, 1.5294445074384282, 2.0256997152371117, 2.3735779680591866, 2.1717896521921958, 1.9349769037725535, 1.9292926525456702, 1.8900690078032025, 2.103887043476508, 1.6529235269341618, 1.7130814156019476, 1.5448533190069618, 1.558845049682008, 1.8060854928104624, 1.7710534819502872, 2.1573527321977477, 2.0488654773237176, 1.9023940660464798, 2.317880081122916, 2.0491843390616054, 2.03294309057915, 2.0176012887566004, 1.7890405674543772, 1.8575555680882567, 1.7000954122166583, 1.4873463636502005, 1.511384115518552, 1.5043557954523565, 1.533034764114871, 1.0933246626239996, 0.9127935329799383, 1.2417564495255191, 1.0167829357207065, 0.9664202956213114, 1.0582416149582665, 1.1569715535234306, 0.5768023264132084, 1.1050977094466552, 0.5847924150668743, 0.45592129133557274, 0.24183828087068812, 0.0, 0.12364404629862272, 0.10220181560617074, 0.023409979735718147, 0.33710851723988466, 0.5645019056154826, 1.0529488910612181, 0.8356810102910077, 1.1612277239821642, 1.4048025599695682, 0.9788251835409818, 1.065566109173603, 1.1265188192832336, 0.7383246502511929, 1.302234346585656, 1.3817736073450526, 1.0052681004537352, 1.2796855937453406, 1.3721447372237687, 1.717317486407791, 2.115240878284369, 1.8957089055771543, 2.341542636171747, 2.3091270534804034, 2.454992667623419, 2.3133178003670487, 2.3798605152616132, 2.667835877102375, 2.1495485786125506, 2.2144169392623367, 2.13515696267885, 1.877125804752454, 1.691403908276909, 1.6640736658171855, 1.6604027092495595, 1.7337884700387396, 1.4590855568879795, 1.5739966895286754, 1.7050689468142664, 1.3993075010101648, 1.2451384020244403, 1.065814902817119, 0.8624288421395364, 0.8404054244257713, 0.38542130757740584, 0.3872776215923663, 0.4279972496430486, 0.1550282159769177, 0.4359657680397648, 0.8247729965642788, 0.7884566596580946, 0.8948835811646515, 0.784849066797717, 0.8292899794223687, 1.0089593295087507, 0.6575691549302717, 0.928964987687128, 0.6250917786244993, 0.6260214766995389, 0.8831326200441345, 0.7817960373796378, 1.1759352554437095, 1.473162169445875, 1.1711612745673703, 1.7079289569162754, 1.7080810466077418, 2.313625265422089, 2.388016827981736, 1.9472058461001212, 2.2048777000884443, 2.133684992551015, 2.093591821100649, 2.365787761040414, 2.28316696564603, 2.1083929510337205, 1.9603607697317327, 1.9086314558996238, 1.9236735706990058, 1.812829449194926, 1.6083405051399307, 1.876186154392781, 1.7892175633543104, 1.7049071679951682, 1.8468236963895572, 1.4862931541436701, 1.564502945949525, 1.58387330554499, 1.0977574474319665, 1.0689461428280727, 0.5053246681541153, 0.5479840292360696, 0.9143449085961759, 0.31953659575831345, 0.7947972994502414, 0.7522131973296233, 0.8934735454424163, 1.1679739248767398, 0.8076305938531714, 0.9930760015502712, 0.706511235197135, 0.3907913028728904, 0.7585700000620486, 0.5229509998264882, 0.43409009707898694, 0.5505501587124133, 0.39920338998921695, 1.074320606982612, 1.0618775496120214, 1.3089000167649754, 1.429033763627369, 1.5479031869223323, 1.804715766742174, 1.8178293369312615, 2.1586248520529514, 2.4266410387427046, 2.488738517557438, 2.351994332658617, 2.407582187667835, 2.234007079935928, 2.126128459728418, 2.0977241197479333, 1.7654263590407382, 1.8574975434342924, 1.8827142664424978, 1.7976636400575885, 2.0938803623013795, 1.8559728453690036, 2.154976173763664, 1.9105143501177535, 1.2421170297661706, 1.4748307981285154, 0.9509731064885586, 0.3453322390257091, 0.19016947372235332, 0.0, 0.1587604664187092, 0.0, 0.0, 0.49343456207141934, 0.06917847721839866, 0.5852467586695628, 0.7699144551146012, 0.22121349391228007, 0.3319686799581645, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.30541289453427023, 0.12040428686829231, 0.5963855878781643, 1.1957182645065434, 1.284196493086, 1.1668453789685544, 2.025601364325454, 2.2646246962067647, 1.5668237945679777, 2.3417348699165212, 2.2929350241410393, 2.5610175170607468, 2.5084079287666485, 2.356805558810395, 2.8485574536525324, 2.9653646924647457, 3.0658402264620883, 3.3349104543754584, 3.237747993557129, 3.035195668076003, 2.504818641495555, 2.349513543112881, 2.769621936378838])

# ---- model code below ----
"""
Propose a non‑negative step‑function that minimises
2·n·max(conv(a,a)) / (sum(a))².

The algorithm builds on the previous L‑BFGS‑based optimiser but adds
three new ideas:

1. **Pair‑sum projection** – enforce a_i + a_{n‑1‑i} = 2 (the mean
   stays 1).  This dramatically lowers the autocorrelation at the
   centre lag and often reduces the global maximum.
2. **Linear up‑sampling** – repeatedly interpolate the current best
   vector to higher resolution (2×, 4×, …).  More points give the optimiser
   finer control over the shape while keeping the average mass equal to 1.
3. **Hybrid search** – cheap random starts (including the pair‑sum
   constrained family), short‑vector LP refinements and a multi‑stage
   refinement loop that alternates between up‑sampling, projection and
   local perturbations.

All work is time‑boxed (≈1000 s) and the best candidate seen so far is
always kept.  The final sequence is clipped to the problem limits
(≤600 000 entries, each ≤1000) before returning.
"""

import time
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from scipy.optimize import Bounds, minimize, linprog, minimize_scalar

# ----------------------------------------------------------------------
# Global limits (must respect the competition limits)
BUDGET_SECONDS = 1000.0
MAX_POINTS = 600_000

# ----------------------------------------------------------------------
class SearchDeadline(RuntimeError):
    """Raised when the optimisation time‑budget is exceeded."""
    pass


# ----------------------------------------------------------------------
def normalize_heights(heights):
    """
    Clip to non‑negative, set a positive scale (mean = 1) and
    return a 1‑D float64 array.
    """
    h = np.maximum(np.asarray(heights, dtype=np.float64), 0.0)
    if h.ndim != 1 or h.size == 0 or not np.isfinite(h).all():
        h = np.ones(128, dtype=np.float64)
    if h.mean() == 0:
        h = np.ones_like(h)
    return h / h.mean()


# ----------------------------------------------------------------------
def fast_score(h):
    """
    Exact evaluation of the objective (without the clipping steps of the
    public evaluate_sequence).  Returns a float.
    """
    n = len(h)
    nfft = next_fast_len(2 * n - 1)
    spectrum = rfft(h, nfft)
    conv = irfft(spectrum * spectrum, nfft)[: 2 * n - 1]
    return float(2.0 * n * conv.max() / np.sum(h) ** 2)


# ----------------------------------------------------------------------
def minimax_objective(h, context):
    """
    Smooth approximation of max(conv) with analytic gradient.
    The context dict carries the deadline, FFT length, the best
    candidate seen so far, the current best score and the temperature.
    """
    if time.monotonic() >= context["deadline"]:
        raise SearchDeadline

    h = np.asarray(h, dtype=np.float64)
    mass = float(h.sum())
    if mass <= 1e-100:
        return 1e10, -np.ones_like(h)

    n = len(h)

    # convolution via FFT
    spectrum = rfft(h, context["nfft"])
    conv = irfft(spectrum * spectrum, context["nfft"])[: 2 * n - 1]
    scale = 2.0 * n / mass ** 2
    ratios = scale * conv                     # values whose max we take
    peak = float(ratios.max())

    # keep the best ever seen
    if np.isfinite(peak) and peak < context["score"]:
        context["score"], context["best"] = peak, h.copy()

    # smooth‑max (log‑sum‑exp)
    T = context["temperature"]
    w = np.exp((ratios - peak) / T)
    w_sum = float(w.sum())
    w /= w_sum
    loss = peak + T * np.log(w_sum)

    # gradient of the smooth max
    corr = irfft(rfft(w, context["nfft"]) * spectrum.conj(),
                 context["nfft"])[:n]
    grad = 2.0 * scale * corr - 2.0 * np.dot(w, ratios) / mass
    return float(loss), grad


# ----------------------------------------------------------------------
def polish(h, deadline, fine=False):
    """
    Run a temperature‑annealed L‑BFGS optimiser.
    If ``fine`` is True a longer schedule with smaller temperatures is used.
    """
    x = normalize_heights(h)
    n = len(x)
    context = {
        "deadline": deadline,
        "nfft": next_fast_len(2 * n - 1),
        "best": x.copy(),
        "score": fast_score(x),
    }

    # temperature schedule — a finer schedule when ``fine`` is requested
    if fine:
        temps = [
            0.8, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01,
            0.005, 0.002, 0.001, 5e-4, 2e-4, 1e-4,
            5e-5, 2e-5, 1e-5, 5e-6, 2e-6, 1e-6,
            5e-7, 2e-7, 1e-7, 5e-8, 2e-8, 1e-8,
        ]
    else:
        temps = [
            0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01,
            0.005, 0.002, 0.001, 5e-4, 2e-4, 1e-4,
            5e-5, 2e-5, 1e-5, 5e-6, 2e-6, 1e-6,
        ]

    try:
        for T in temps:
            context["temperature"] = T
            result = minimize(
                minimax_objective,
                x,
                args=(context,),
                jac=True,
                method="L-BFGS-B",
                bounds=Bounds(0.0, np.inf),
                options={
                    "maxiter": 1200,
                    "maxcor": 20,
                    "ftol": 1e-16,
                    "gtol": 1e-12,
                    "maxls": 30,
                },
            )
            if not np.isfinite(result.x).all():
                break
            x = result.x
            # Renormalise after each temperature so that the problem stays scale‑free
            if x.mean() > 0:
                x = x / x.mean()
    except SearchDeadline:
        pass

    # Return the best candidate ever seen during the run.
    return normalize_heights(context["best"]), context["score"]


# ----------------------------------------------------------------------
def coarse_lp(h, deadline):
    """
    Exact linear‑programming step for short vectors (≤512).
    Tries to increase total mass while keeping all lags ≤ current peak.
    """
    if len(h) > 512:
        return h, fast_score(h)

    x = normalize_heights(h)
    n = len(x)
    nfft = next_fast_len(2 * n - 1)

    # Build index tables for each lag
    lags = np.arange(2 * n - 1)[:, None] - np.arange(n)[None, :]
    valid = (lags >= 0) & (lags < n)
    indices = np.clip(lags, 0, n - 1)

    best, best_score = x.copy(), fast_score(x)

    while time.monotonic() + 0.05 < deadline:
        spectrum = rfft(x, nfft)
        conv = irfft(spectrum * spectrum, nfft)[: 2 * n - 1]

        # LP: maximise total mass under the current peak bound
        result = linprog(
            -np.ones(n),                     # maximize sum(x)
            A_ub=x[indices] * valid,
            b_ub=np.full(2 * n - 1, conv.max()),
            bounds=(0.0, None),
            method="highs",
            options={"time_limit": max(0.01, min(2.0, deadline - time.monotonic()))},
        )
        if not result.success or result.x.sum() <= 0:
            break

        direction = result.x * (n / result.x.sum()) - x
        delta = rfft(direction, nfft)
        linear = irfft(2.0 * spectrum * delta, nfft)[: 2 * n - 1]
        quadratic = irfft(delta * delta, nfft)[: 2 * n - 1]

        step = minimize_scalar(
            line_score,
            args=(conv, linear, quadratic, n),
            bounds=(0.0, 1.0),
            method="bounded",
            options={"xatol": 1e-8, "maxiter": 45},
        )
        if step.fun >= best_score - 1e-12:
            break

        x += float(step.x) * direction
        if step.fun < best_score:
            best, best_score = x.copy(), float(step.fun)

    return normalize_heights(best), best_score


def line_score(t, base, linear, quadratic, n):
    """Quadratic model used in the line search."""
    return float(2.0 * np.max(base + t * linear + t * t * quadratic) / n)


# ----------------------------------------------------------------------
def perturb(h, rng):
    """Apply a modest random local change to a candidate."""
    cand = h.copy()
    n = len(cand)

    if rng.random() < 0.5:
        # random block scaling
        width = int(rng.integers(1, max(2, n // 6)))
        start = int(rng.integers(0, n - width + 1))
        cand[start : start + width] *= np.exp(rng.normal(0.0, 0.3))
    else:
        # transfer a small amount between neighbours (checkerboard)
        parity = int(rng.integers(2))
        left = np.arange(parity, n - 1, 2)
        transfer = rng.uniform(-0.25, 0.25, len(left))
        transfer *= np.minimum(cand[left], cand[left + 1])
        cand[left] += transfer
        cand[left + 1] -= transfer

    return normalize_heights(cand)


def fresh_shape(n, rng, attempt):
    """Generate a diverse family of generic starting shapes."""
    x = (np.arange(n) + 0.5) / n

    if attempt % 3 == 0:
        h = rng.lognormal(0.0, 0.7, n)
    elif attempt % 3 == 1:
        p = rng.uniform(0.15, 0.8)
        q = rng.uniform(0.15, 0.8)
        h = x ** (-p)
        h += rng.uniform(0.0, 1.0) * (1.0 - x) ** (-q)
        h *= rng.uniform(0.7, 1.3, n)
    else:
        knots = rng.uniform(0.0, 2.0, 12)
        h = np.interp(x, np.linspace(0.0, 1.0, len(knots)), knots)
        h *= rng.uniform(0.8, 1.2, n)
        start = int(rng.integers(0, n // 2))
        width = int(rng.integers(1, n // 4))
        h[start : start + width] = 0.0

    return normalize_heights(h)


def fresh_pair_shape(n, rng):
    """
    Random shape that satisfies a_i + a_{n‑1‑i} = 2 (pair‑sum constraint).
    The mean is automatically 1, so only normalisation is required.
    """
    m = n // 2
    left = rng.uniform(0.0, 2.0, size=m)          # values in [0,2]
    if n % 2 == 1:
        middle = np.full(1, 1.0)
        h = np.concatenate([left, middle, 2.0 - left[::-1]])
    else:
        h = np.concatenate([left, 2.0 - left[::-1]])
    return normalize_heights(h)


def upsample_interpolate(h, factor):
    """Linear interpolation to increase resolution by an integer factor."""
    n = len(h)
    new_n = n * factor
    old_pos = np.arange(n, dtype=np.float64)
    new_pos = np.linspace(0, n - 1, new_n, dtype=np.float64)
    up = np.interp(new_pos, old_pos, h)
    return up


def enforce_pair_constraint(h):
    """
    Project a vector onto the set a_i + a_{n‑1‑i} = 2.
    The projection is (h + (2 - h[::-1])) / 2 which keeps the total sum
    exactly n (i.e. mean = 1).
    """
    return (h + (2.0 - h[::-1])) * 0.5


# ----------------------------------------------------------------------
def propose_candidate(seed=42, budget_s=BUDGET_SECONDS, **_):
    """
    Main entry point used by the grader.
    Returns a list of non‑negative heights (≤600 000 entries) that
    minimises the evaluation function within the given time budget.
    """
    start = time.monotonic()
    deadline = start + max(0.0, float(budget_s))

    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Initialise from a previously‑found sequence if it exists
    if "height_sequence_1" in globals():
        init = np.asarray(globals()["height_sequence_1"], dtype=np.float64)
        if init.ndim == 1 and 1 <= init.size <= MAX_POINTS:
            best = normalize_heights(np.clip(init, 0.0, 1000.0))
        else:
            best = np.ones(128, dtype=np.float64)
    else:
        best = np.ones(128, dtype=np.float64)

    best_score = fast_score(best)
    print(f"Initial score: {best_score:.12f}", flush=True)

    # ------------------------------------------------------------------
    # Phase 1 – cheap random exploration on short vectors
    coarse_deadline = min(deadline, start + 0.25 * budget_s)
    attempt = 0
    while time.monotonic() < coarse_deadline:
        n = int(rng.choice([256, 512, 1024]))
        # 2/3 of the starts are generic, 1/3 respect the pair‑sum constraint
        if rng.random() < 0.33:
            cand = fresh_pair_shape(n, rng)
        else:
            cand = fresh_shape(n, rng, attempt)

        # give each candidate a few seconds to polish
        cand_dead = min(
            coarse_deadline,
            time.monotonic() + max(0.2, min(2.5, budget_s / 30.0)),
        )
        cand, cand_score = polish(cand, cand_dead, fine=False)

        # optional LP refinement for very short candidates
        if len(cand) <= 512:
            lp_dead = min(coarse_deadline,
                          time.monotonic() + 0.8)
            cand, cand_score = coarse_lp(cand, lp_dead)

        if cand_score < best_score:
            best, best_score = cand, cand_score
            print(f"Coarse new best (attempt {attempt}) n={len(best)} "
                  f"score={best_score:.12f}", flush=True)
        attempt += 1

    # ------------------------------------------------------------------
    # Phase 2 – up‑sample the current best repeatedly and re‑optimise
    factor = 2
    while time.monotonic() + 0.5 < deadline and len(best) * factor <= MAX_POINTS:
        cand = upsample_interpolate(best, factor)
        cand = normalize_heights(cand)               # keep mean = 1

        # allocate a modest slice of the remaining budget
        remaining = deadline - time.monotonic()
        slice_time = min(remaining * 0.15, max(0.3, min(20.0, remaining / 4)))
        cand_dead = time.monotonic() + slice_time

        cand, cand_score = polish(cand, cand_dead, fine=True)

        # enforce pair‑sum constraint (often improves the max‑lag)
        proj = enforce_pair_constraint(cand)
        proj = normalize_heights(proj)
        proj_score = fast_score(proj)
        if proj_score < cand_score:
            cand, cand_score = proj, proj_score

        if cand_score < best_score:
            best, best_score = cand, cand_score
            print(f"Upsample ×{factor} new best n={len(best)} score={best_score:.12f}",
                  flush=True)

        factor = min(factor * 2, 8)   # grow geometrically but stop at 8×

    # ------------------------------------------------------------------
    # Phase 3 – iterative refinement (repeat / perturb / project)
    stage = 0
    while time.monotonic() + 0.5 < deadline:
        cand = best.copy()

        # Cycle through three complementary moves
        if stage % 3 == 0 and len(best) * 2 <= MAX_POINTS:
            # higher‑resolution copy (interpolated, not just repeated)
            cand = upsample_interpolate(best, 2)
        elif stage % 3 == 1:
            cand = perturb(best, rng)          # local random move
        elif stage % 3 == 2:
            cand = enforce_pair_constraint(best)  # force a_i + a_{n‑1‑i}=2

        # Re‑normalise after the move
        cand = normalize_heights(cand)

        # Allocate a slice of the remaining budget
        remaining = deadline - time.monotonic()
        slice_time = min(remaining / 3.0, max(0.2, min(30.0, remaining / 5)))
        cand_dead = time.monotonic() + slice_time

        cand, cand_score = polish(cand, cand_dead, fine=True)

        # One cheap projection step – often beneficial
        proj = enforce_pair_constraint(cand)
        proj = normalize_heights(proj)
        proj_score = fast_score(proj)
        if proj_score < cand_score:
            cand, cand_score = proj, proj_score

        if cand_score < best_score - 1e-12:
            best, best_score = cand, cand_score
            print(f"Improved at stage {stage} n={len(best)} "
                  f"score={best_score:.12f} elapsed={time.monotonic() - start:.1f}s",
                  flush=True)

        stage += 1

    # ------------------------------------------------------------------
    # Final polishing using the whole remaining time budget
    try:
        best, best_score = polish(best, deadline, fine=True)
    except Exception as exc:
        print(f"Final polishing failed: {exc}", flush=True)

    # Final projection onto the pair‑sum manifold (helps a little)
    best = enforce_pair_constraint(best)
    best = normalize_heights(best)

    # ------------------------------------------------------------------
    # Enforce competition limits (clipping & length)
    best = np.clip(best, 0.0, 1000.0)
    if len(best) > MAX_POINTS:
        best = best[:MAX_POINTS]
    if best.max() > 1000.0:
        best = best * (1000.0 / best.max())

    print(f"Best final n={len(best)} score={best_score:.12f}", flush=True)
    return best.tolist()