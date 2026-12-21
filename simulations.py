"""Data-generating models for the MARS experiments.

Scenarios S1 to S7 (illustrations with a known best method), Scenario 8 (multi-method competition), and the
data-generating processes of the factorial study. All values are accuracies (higher is better).
"""
import io
import numpy as np
import pandas as pd
from scipy.stats import rankdata

N = 40


def _b(rng, lo=0.55, hi=0.85):
    return rng.uniform(lo, hi, (N, 1))


def s1_magnitude(rng):
    b, half = _b(rng), np.arange(N)[:, None] < N // 2
    X = np.hstack([b, np.where(half, b - 0.30, b + 0.005), b - 0.40])
    return X + 0.001 * rng.standard_normal(X.shape)


def _pick(rng, n):
    """Indicator of exactly n of the N datasets, chosen at random."""
    return (np.argsort(np.argsort(rng.random(N))) < n)[:, None]


def s2_consistency(rng):
    b, fail = _b(rng), _pick(rng, 11)
    X = np.hstack([np.where(fail, b - 0.50, b + 0.03), b, b - 0.35])
    return X + 0.01 * rng.standard_normal(X.shape)


def s2_consistency_v1(rng):
    """First version of Scenario 2, kept for the framework figure (Figure 1)."""
    b, fail = _b(rng), rng.random((N, 1)) < 0.25
    X = np.hstack([np.where(fail, b - 0.50, b + 0.01), b, b - 0.35])
    return X + 0.01 * rng.standard_normal(X.shape)


def s3_stability(rng):
    b, win = _b(rng), _pick(rng, 28)
    X = np.hstack([b, np.where(win, b + 0.10, b - 0.45), b - 0.30])
    return X + 0.01 * rng.standard_normal(X.shape)


def s4_noise(rng):
    b, fail = _b(rng), rng.random((N, 1)) < 0.25
    X = np.hstack([b, np.where(fail, b - 0.50, b + 0.0002), b - 0.10])
    return X + 0.0001 * rng.standard_normal(X.shape)


def s5_survivor(rng):
    edge, b = rng.random((N, 1)) < 0.25, rng.uniform(0.94, 0.96, (N, 1))
    easy = np.hstack([b, b + 0.001, b + 0.002]) + 0.0003 * rng.standard_normal((N, 3))
    hard = np.hstack([np.full((N, 1), 0.94), np.full((N, 1), 0.40), np.full((N, 1), 0.35)])
    return np.where(edge, hard + 0.01 * rng.standard_normal((N, 3)), easy)


def s6_failures(rng):
    """Random failures: every method fails on a dataset with probability 0.1, independently, and loses 0.5.
    A is better than B by 0.02 on every dataset, so it also has the highest expected accuracy."""
    b = _b(rng)
    X = np.hstack([b + 0.02, b, b - 0.10]) + 0.01 * rng.standard_normal((N, 3))
    return X - 0.50 * (rng.random((N, 3)) < 0.10)


def s7_scales(rng):
    """Heterogeneous scales: 32 easy datasets with spread s = 0.02 and 8 hard ones with s = 0.15. In units of its
    dataset's spread, A is ahead of B by 1 on the easy datasets and B ahead of A by 1 on the hard ones, with random
    differences (standard normal in the same units). A is the best method in every scale-free sense, B has the higher
    expected raw accuracy."""
    hard = np.arange(N)[:, None] < 8
    s = np.where(hard, 0.15, 0.02)
    b = np.where(hard, rng.uniform(0.55, 0.75, (N, 1)), rng.uniform(0.85, 0.93, (N, 1)))
    theta = np.where(hard, [0.0, 1.0, -2.0], [1.0, 0.0, -2.0])
    return b + s * (theta + rng.standard_normal((N, 3)))


BASE8 = np.array([0.92, 0.90, 0.89, 0.85, 0.82, 0.78, 0.75, 0.60])


def s8_competition_model(rng):
    X = BASE8 + rng.normal(0, 0.05, (N, 1)) + rng.normal(0, 0.02, (N, len(BASE8)))
    return np.clip(X, 0, 1)


# Scenario 8 exactly as used in the paper (one draw of the model above), embedded inline
_COMPETITION_CSV = """observation,subject,value
DS_01,A,0.9222293461175648
DS_01,B,0.8941737340648716
DS_01,C,0.8739609662676777
DS_01,D,0.8481059309803224
DS_01,E,0.814194452354637
DS_01,F,0.7919910879855399
DS_01,G,0.7658188976282727
DS_01,Baseline,0.5773317350239847
DS_02,A,0.8716676941078203
DS_02,B,0.9043746285468343
DS_02,C,0.8916744631627022
DS_02,D,0.8246924363959991
DS_02,E,0.7740699185569131
DS_02,F,0.7478497694246194
DS_02,G,0.7458377747351475
DS_02,Baseline,0.5725887961625813
DS_03,A,0.9338924238685337
DS_03,B,0.9056662418138549
DS_03,C,0.8692479171064915
DS_03,D,0.8533363583241393
DS_03,E,0.8070540898961364
DS_03,F,0.7763458023428566
DS_03,G,0.7349940608655128
DS_03,Baseline,0.585347265718061
DS_04,A,0.8973382372122676
DS_04,B,0.8690535878018361
DS_04,C,0.8242394017912534
DS_04,D,0.8299467422064774
DS_04,E,0.8428599934920996
DS_04,F,0.7189406744672848
DS_04,G,0.6987787749164832
DS_04,Baseline,0.5184143116355291
DS_05,A,0.9270726429320757
DS_05,B,0.9304713302241571
DS_05,C,0.8764316705369425
DS_05,D,0.8688023074392324
DS_05,E,0.8064128590290306
DS_05,F,0.7760191916274194
DS_05,G,0.7496913804008668
DS_05,Baseline,0.5642829106990328
DS_06,A,0.8448469224100409
DS_06,B,0.8767529433779407
DS_06,C,0.8484753004998151
DS_06,D,0.8132072472447572
DS_06,E,0.7786618753737105
DS_06,F,0.7154504140036103
DS_06,G,0.7100236498890711
DS_06,Baseline,0.5537062473425457
DS_07,A,0.8464828700069013
DS_07,B,0.8626505312330451
DS_07,C,0.849225029179881
DS_07,D,0.770319983302645
DS_07,E,0.7451317976323341
DS_07,F,0.6655933495072002
DS_07,G,0.6711495853387437
DS_07,Baseline,0.49870323309288145
DS_08,A,0.8634330216622385
DS_08,B,0.7986909236936623
DS_08,C,0.8528677462614133
DS_08,D,0.7774434574101411
DS_08,E,0.7743305781962463
DS_08,F,0.7288651564633186
DS_08,G,0.6657892355539611
DS_08,Baseline,0.520757774854149
DS_09,A,0.8646180812401435
DS_09,B,0.8338423509099926
DS_09,C,0.8207779600972137
DS_09,D,0.8235675301291112
DS_09,E,0.7917000496255007
DS_09,F,0.7585306049890415
DS_09,G,0.6991491865011008
DS_09,Baseline,0.5351698862299378
DS_10,A,0.9829890642770713
DS_10,B,0.9619904447819987
DS_10,C,0.9833796167961132
DS_10,D,0.9276877710707054
DS_10,E,0.8616870418814742
DS_10,F,0.8074503958084153
DS_10,G,0.8018956959334574
DS_10,Baseline,0.6501033649754638
DS_11,A,0.973672825784107
DS_11,B,0.9318946595373462
DS_11,C,0.9158487817808221
DS_11,D,0.8456489150942769
DS_11,E,0.8340610353960308
DS_11,F,0.8288737899983433
DS_11,G,0.7758362896890959
DS_11,Baseline,0.5990525730457209
DS_12,A,0.9107025029556352
DS_12,B,0.904015046278817
DS_12,C,0.8895092852933567
DS_12,D,0.8872213015483099
DS_12,E,0.8242632212345682
DS_12,F,0.818807596111557
DS_12,G,0.8041877024373875
DS_12,Baseline,0.6224552012055856
DS_13,A,0.8827693221385253
DS_13,B,0.926120116352588
DS_13,C,0.875822787884371
DS_13,D,0.8478533233823474
DS_13,E,0.8077008170426665
DS_13,F,0.7597610204695132
DS_13,G,0.7437074375913759
DS_13,Baseline,0.5597318404966493
DS_14,A,1.0
DS_14,B,0.9921378501287025
DS_14,C,0.9834901566872046
DS_14,D,0.9387396088230231
DS_14,E,0.9397074926263281
DS_14,F,0.8361063571445646
DS_14,G,0.8511940871757881
DS_14,Baseline,0.7226066621151723
DS_15,A,0.8929301884036542
DS_15,B,0.9095006093033742
DS_15,C,0.8690654897486697
DS_15,D,0.8020949751291918
DS_15,E,0.8369755448538867
DS_15,F,0.7909674646406716
DS_15,G,0.711847635773111
DS_15,Baseline,0.6071553955723483
DS_16,A,0.9361726512890635
DS_16,B,0.8788824720636434
DS_16,C,0.9235992571707061
DS_16,D,0.9067244671229956
DS_16,E,0.8347264418216387
DS_16,F,0.7926242500518715
DS_16,G,0.7704608065412398
DS_16,Baseline,0.6195175745252428
DS_17,A,0.9847073227501478
DS_17,B,0.913440446021668
DS_17,C,0.9300088926811694
DS_17,D,0.9038125771671544
DS_17,E,0.848042343592545
DS_17,F,0.8304513147713407
DS_17,G,0.7824399381621064
DS_17,Baseline,0.6454521267501251
DS_18,A,0.8811868132575145
DS_18,B,0.90455566007418
DS_18,C,0.8924892715657428
DS_18,D,0.8230892268437748
DS_18,E,0.8079758733492265
DS_18,F,0.723522666675013
DS_18,G,0.7192598234786642
DS_18,Baseline,0.5684220980782759
DS_19,A,1.0
DS_19,B,1.0
DS_19,C,1.0
DS_19,D,0.9886929044973753
DS_19,E,0.9586304107902553
DS_19,F,0.921165837218903
DS_19,G,0.9035881924853365
DS_19,Baseline,0.7446262353194628
DS_20,A,0.8826179411514928
DS_20,B,0.8590992961642404
DS_20,C,0.8636190070111792
DS_20,D,0.8203629405661628
DS_20,E,0.7695438685855641
DS_20,F,0.7716983063110732
DS_20,G,0.7341074441479455
DS_20,Baseline,0.5778871028895087
DS_21,A,0.9940229162716798
DS_21,B,0.9670732819219663
DS_21,C,0.9462888464318887
DS_21,D,0.9062184006565186
DS_21,E,0.8804894449067514
DS_21,F,0.8859174782025442
DS_21,G,0.7967126987679933
DS_21,Baseline,0.6610949917515404
DS_22,A,0.9247891892356098
DS_22,B,0.9229582917473166
DS_22,C,0.8961888060597499
DS_22,D,0.8556013039073141
DS_22,E,0.8041305997217781
DS_22,F,0.7642671915579379
DS_22,G,0.754824500476386
DS_22,Baseline,0.6060213686868924
DS_23,A,0.9471723967155775
DS_23,B,0.9691942618984413
DS_23,C,0.9601863639747743
DS_23,D,0.8830228324367319
DS_23,E,0.8765395272361465
DS_23,F,0.8868079810262166
DS_23,G,0.7982680732266452
DS_23,Baseline,0.621298908003443
DS_24,A,0.889129383216244
DS_24,B,0.902959174501786
DS_24,C,0.8965241599489477
DS_24,D,0.8621143175929156
DS_24,E,0.8438579059446767
DS_24,F,0.7926557663244148
DS_24,G,0.7599987925074361
DS_24,Baseline,0.6016969208092653
DS_25,A,0.8932943336582216
DS_25,B,0.8504934845527664
DS_25,C,0.8265922733772935
DS_25,D,0.8407512658756356
DS_25,E,0.7729399491762198
DS_25,F,0.7109396449578048
DS_25,G,0.7239350257413764
DS_25,Baseline,0.5528158991840918
DS_26,A,0.9299084803767121
DS_26,B,0.9008118389649737
DS_26,C,0.8761255640480082
DS_26,D,0.8399495712631069
DS_26,E,0.7879870560426295
DS_26,F,0.7479164414877044
DS_26,G,0.7547869183070985
DS_26,Baseline,0.5978404616277757
DS_27,A,0.9940399817045011
DS_27,B,0.9993120300628825
DS_27,C,0.9727841220098496
DS_27,D,0.9493163395447445
DS_27,E,0.8826734345566482
DS_27,F,0.8602818801830491
DS_27,G,0.8012824492062235
DS_27,Baseline,0.6720961542002898
DS_28,A,0.8552054168694625
DS_28,B,0.8030983909047215
DS_28,C,0.7799595458240375
DS_28,D,0.7616762413902854
DS_28,E,0.7408957439948132
DS_28,F,0.7124916073830438
DS_28,G,0.6224110037968504
DS_28,Baseline,0.5491776014296009
DS_29,A,0.8731681216681377
DS_29,B,0.8312382942193046
DS_29,C,0.9026684212832924
DS_29,D,0.8007830465413937
DS_29,E,0.752770543848401
DS_29,F,0.7160891062989592
DS_29,G,0.6801009529343567
DS_29,Baseline,0.5705374349547502
DS_30,A,0.9386290076505663
DS_30,B,0.8935406335734899
DS_30,C,0.9250964199126501
DS_30,D,0.8790008873763101
DS_30,E,0.874073880279449
DS_30,F,0.8075732042972383
DS_30,G,0.7865560401541153
DS_30,Baseline,0.6382102383266081
DS_31,A,0.9097759364507944
DS_31,B,0.8845702525232874
DS_31,C,0.8624563358066013
DS_31,D,0.815661377792457
DS_31,E,0.8046002516097696
DS_31,F,0.7460162794445093
DS_31,G,0.7249874416401456
DS_31,Baseline,0.5979220279017156
DS_32,A,0.8969948941828725
DS_32,B,0.8898794104564023
DS_32,C,0.8856147135970477
DS_32,D,0.8111867493324925
DS_32,E,0.7887356845320693
DS_32,F,0.762016321474848
DS_32,G,0.7500470278263497
DS_32,Baseline,0.5786831209159142
DS_33,A,0.9671589111164259
DS_33,B,0.9116315946088247
DS_33,C,0.9102447854436182
DS_33,D,0.8838743081451609
DS_33,E,0.8642453546609739
DS_33,F,0.8214522518261469
DS_33,G,0.7972047033310028
DS_33,Baseline,0.6588681751787246
DS_34,A,0.9447105078449838
DS_34,B,0.9024381629298469
DS_34,C,0.8617707032428232
DS_34,D,0.8425125305404954
DS_34,E,0.8178163052053752
DS_34,F,0.7800035334441524
DS_34,G,0.7027644776257097
DS_34,Baseline,0.5880668844588333
DS_35,A,0.9136722442526801
DS_35,B,0.8827558704437957
DS_35,C,0.8684319330701921
DS_35,D,0.8883504656645046
DS_35,E,0.8025982165917597
DS_35,F,0.7657481987459326
DS_35,G,0.7457099900758127
DS_35,Baseline,0.5990970898931425
DS_36,A,0.9823213671258554
DS_36,B,0.9415603051064215
DS_36,C,0.965650254657629
DS_36,D,0.8848574218971499
DS_36,E,0.8419539197577482
DS_36,F,0.8479509189628829
DS_36,G,0.7868987318403843
DS_36,Baseline,0.6414043514948461
DS_37,A,0.8961479513916933
DS_37,B,0.8935933543352812
DS_37,C,0.8913343670251068
DS_37,D,0.7798743155903604
DS_37,E,0.7942846405445687
DS_37,F,0.7574074697095879
DS_37,G,0.6895176141820636
DS_37,Baseline,0.5629301946955257
DS_38,A,0.9033985404226282
DS_38,B,0.8477206247425472
DS_38,C,0.8182262579942873
DS_38,D,0.8116997364928032
DS_38,E,0.7885929166058446
DS_38,F,0.726976918127787
DS_38,G,0.6837881767778248
DS_38,Baseline,0.5210116658213533
DS_39,A,0.9344611443437233
DS_39,B,0.9183577657897267
DS_39,C,0.9265959511096247
DS_39,D,0.8228295639119815
DS_39,E,0.8216575781493047
DS_39,F,0.7974171702913602
DS_39,G,0.7888280250867294
DS_39,Baseline,0.6184902418097654
DS_40,A,0.9188688034059327
DS_40,B,0.9196177697505272
DS_40,C,0.8950419641228422
DS_40,D,0.8306894472156402
DS_40,E,0.7999752049843037
DS_40,F,0.8324051682115811
DS_40,G,0.7667052417929995
DS_40,Baseline,0.5898644816976791
"""




def s8_competition_paper():
    return pd.read_csv(io.StringIO(_COMPETITION_CSV))


def make_frame(X, names):
    """(N, k) matrix -> long format with columns observation, subject, value."""
    return pd.DataFrame({"observation": np.repeat([f"D{i:02d}" for i in range(len(X))], len(names)),
                         "subject": np.tile(names, len(X)), "value": np.clip(X, 0, 1).ravel()})


ABC, S8N = list("ABC"), list("ABCDEFG") + ["Baseline"]
# best: index of the truly best method (highest expected accuracy)
SCENARIOS = {
    "S1": dict(title="Magnitude", gen=s1_magnitude, names=ABC, best=0),
    "S2": dict(title="Consistency", gen=s2_consistency, names=ABC, best=1),
    "S3": dict(title="Stability", gen=s3_stability, names=ABC, best=0),
    "S4": dict(title="Noise", gen=s4_noise, names=ABC, best=0),
    "S5": dict(title="Survivor", gen=s5_survivor, names=ABC, best=0),
    # The diagram of S6 shows the first draw from SEED + 5 on in which the mean prefers B (seed 2036); the mean does
    # so in about 30% of the draws (replicate study).
    "S6": dict(title="Failures", gen=s6_failures, names=ABC, best=0, seed=2036),
    # S7: the best method (A) is defined in units of each dataset's spread, not by expected raw accuracy.
    "S7": dict(title="Scales", gen=s7_scales, names=ABC, best=0),
    "S8": dict(title="Competition", gen=s8_competition_model, names=S8N, best=0),
}


# ----------------------------------------------------------------------------------------------
# Factorial study: dataset difficulty b_i ~ U(0.55, 0.9), dataset noise level sigma_i log-uniform on
# [0.005, 0.03], typical effects mu_j equally spaced on [0, -0.05]; failures subtract U(0.2, 0.5).
# ----------------------------------------------------------------------------------------------
DGPS = ["null", "graded", "heavy_tails", "winners_curse", "fragile_leaders", "ceiling"]


def factorial_gen(dgp, k, n, rng):
    b = rng.uniform(0.55, 0.9, (n, 1))
    sig = np.exp(rng.uniform(np.log(0.005), np.log(0.03), (n, 1)))
    mu, pi, bonus = -0.05 * np.arange(k) / (k - 1), np.zeros(k), np.zeros(k)
    if dgp == "null":                                   # identical methods, 10% random failures
        mu, pi = np.zeros(k), np.full(k, 0.1)
    if dgp == "winners_curse":                          # method 1: +0.015 typically, fails on 20% of datasets
        bonus[0], pi[0] = 0.015, 0.2
    if dgp == "fragile_leaders":                        # the better a method typically is, the more often it fails
        pi = 0.25 * (1 - np.arange(k) / (k - 1))
    if dgp == "heavy_tails":
        noise = rng.standard_t(2, (n, k)) * sig / np.sqrt(2)
    else:
        noise = rng.standard_normal((n, k)) * sig
    X = b + mu + bonus + noise
    X = X - (rng.random((n, k)) < pi) * rng.uniform(0.2, 0.5, (n, k))
    if dgp == "ceiling":                                # half of the datasets saturate; tiny reversed differences
        easy = rng.random(n) < 0.5
        X[easy] = 0.99 - 0.002 * np.arange(k)[::-1] / (k - 1) + 0.001 * rng.standard_normal((easy.sum(), k))
    return np.clip(X, 0, 1)


def factorial_truth(dgp, k, rng, n=100_000):
    """Two notions of superiority: T1 expected accuracy (magnitude), T2 expected rank (frequency); higher is better."""
    X = np.vstack([factorial_gen(dgp, k, n // 20, rng) for _ in range(20)])
    return X.mean(axis=0), -rankdata(-X, axis=1).mean(axis=0)


def null_gen(kind, n, k, rng):
    """Null models for the calibration study (all methods exchangeable)."""
    if kind == "uniform":
        return rng.random((n, k))
    if kind == "ceiling":
        return rng.beta(30, 1.5, (n, k))
    if kind == "ties":
        return np.round(rng.beta(8, 2, (n, k)), 2)
    if kind == "failures":
        b = rng.uniform(0.5, 0.9, (n, 1))
        s = np.exp(rng.uniform(np.log(0.002), np.log(0.05), (n, 1)))
        X = b + s * rng.standard_normal((n, k))
        return np.clip(X - (rng.random((n, k)) < 0.15) * rng.uniform(0.2, 0.5, (n, k)), 0, 1)
    raise ValueError(kind)


NULL_KINDS = ["uniform", "ceiling", "ties", "failures"]
