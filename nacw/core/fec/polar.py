"""5G NR polar code for the NR PBCH (TS 38.212 5.3.1, 5.4.1, 7.1): CRC-24C, CRC interleaver, encoder, rate
matching and a batched CRC-aided successive-cancellation LIST decoder, on NumPy or CuPy.

    e = encode_pbch(a)        # a (..., 32): the PBCH payload after TS 38.212 7.1.1 (G(j)) and 7.1.2 (scrambling)
                              # -> (..., 864) uint8, before the TS 38.211 7.3.3.1 bit scrambling and QPSK
    r = decode_pbch(llr)      # llr (..., 864) float32 after the 7.3.3.1 descrambling, LLR = log P(0)/P(1)
    r.bits, r.ok, r.metric    # (..., 32) uint8 (still 7.1.2-scrambled), (...,) bool CRC ok, (...,) float32

Chain (TS 38.212, downlink: n_max = 9, I_IL = 1, n_PC = 0, I_BIL = 0):
    a (A bits) -> crc24c_attach -> c (K = A + 24) -> CRC interleaver (5.3.1.1) -> c' -> u (N bits: c' on the
    information set in increasing index order, 0 elsewhere, 5.3.1.2) -> d = u G_N (5.3.1.2) -> sub-block
    interleaver y_n = d_J(n) (5.4.1.1) -> bit selection (5.4.1.2) -> e (E bits) [-> channel interleaver
    (5.4.1.3) when I_BIL = 1, uplink only].
The NR PBCH has A = 32, K = 56, E = 864, so N = 512 (`polar_mother_length(56, 864, 9)`) and the bit selection
is a repetition: e_k = y_(k mod 512). `polar_encode` / `polar_decode` are the general (K, E) forms (DCI, UCI).

External check: the encoder (CRC-11 added by the test, n_max = 10, I_IL = 0, I_BIL = 1) reproduces Sionna's
pre-generated 5G polar test vectors bit for bit (test/codes/polar/E45_k30_K41, E70_k32_K43, E70_k28_K39,
E127_k29_K40, E1023_k400_K411: shortening, repetition, puncturing, N = 64..1024; all 100 rows of each file
checked during development, two rows of each embedded in tests/engines/test_polar.py). That covers Q up to
N = 1024, P(i), the E < N pre-freezing of the shortening and E >= 3N/4 puncturing branches, G_N, the bit
selection and the channel interleaver. The CRC interleaver and the PBCH path rest on the tables above and on
the encode / decode round trip.

Conventions
  * Bits are 0/1 uint8 along the LAST axis; leading axes are a batch. Index 0 is the first bit of each sequence
    as TS 38.212 numbers it (a_0, c_0, u_0, d_0, e_0); the CRC parity bits p_0..p_23 are appended MSB first
    (p_0 is the coefficient of D^23 of the remainder), which is the register order `gf2.crc_batch` returns.
  * G_N is the n-th Kronecker power of [[1, 0], [1, 1]] with NO bit-reversal permutation, so d_j is the XOR of
    u_i over every i whose binary ones contain those of j; index N-1 is the most reliable channel.
    `polar_transform` applies it in log2(N) butterfly stages and is its own inverse.
  * LLRs are float32 with LLR = log P(bit = 0) / P(bit = 1): positive means 0. BPSK 0 -> +1 over AWGN with noise
    variance sigma^2 per real dimension gives LLR = 2 y / sigma^2. The decoder is min-sum, so the LLR scale does
    not matter (except that inputs are clipped to +-KNOWN_BIT_LLR and NaN is read as 0).
  * Decoder: SC list of size L over the code tree; f(a, b) = sign(a) sign(b) min(|a|, |b|), g(a, b, u) =
    b + (1 - 2u) a; path metric += |LLR| when a decision disagrees with the sign of its LLR (frozen bits are
    decided 0; a fully frozen sub-tree adds sum(max(-alpha, 0)) over its input LLRs, which equals the sum of
    its leaf penalties exactly under min-sum). Only the information positions split a path; the 2L candidates
    are cut back to L by metric (ties by candidate index, the same on NumPy and CuPy). The L survivors are
    de-interleaved and checked in ONE `gf2.crc_ok` call; the winner is the best metric among those that pass
    (ok = True), else the best metric overall (ok = False).
  * Device tables are built once on the host (lru_cache), read-only, and copied to each device once.

Tables (module constants; read-only NumPy arrays)
  NR_POLAR_Q_1024        TS 38.212 Table 5.3.1.2-1, Q_0^1023 in ascending reliability. Checked entry by entry by
                         the coordinator against srsRAN_4G polar_code.h mother_code_10 (identical); the N = 512
                         subsequence (entries < 512 in order) equals mother_code_9. Tested here: a permutation of
                         0..1023 that respects the polarization partial order (i's ones a subset of j's => j at
                         least as reliable). Pluggable: every function that uses it takes `Q=`.
  NR_POLAR_SUBBLOCK_P    TS 38.212 Table 5.4.1.1-1, P(i), i = 0..31. Coordinator: identical to srsRAN_4G
                         blk_interleaver_5; also identical to Sionna Polar5GEncoder.subblock_interleaving (checked
                         here, 2026-12-19).
  NR_POLAR_CRC_IL_MAX    TS 38.212 Table 5.3.1.1-1, Pi_IL^max(m), m = 0..163. Coordinator: identical to srsRAN_4G
                         polar_interleaver.c; also identical to Sionna Polar5GEncoder.input_interleaver (checked
                         here). Tested: every CRC-24C parity bit comes after all the payload bits it depends on.
  NR_PBCH_PAYLOAD_G      TS 38.212 Table 7.1.1-1, G(j), j = 0..31, as quoted in the catalog record nr_fr1_dl;
                         coordinator: identical to srsRAN_4G pbch_nr.c G[]. Direction a'_G(j) = a_j as srsRAN's
                         pbch_nr_pbch_msg_pack does (`a[G[j]] = bit`).
  NR_PBCH_J_OF_ABAR      j assigned to each generated payload bit abar_i (TS 38.212 7.1.1: SFN bits j = 0.., half
                         frame bit 10, SSB-index bits 11..13, the rest 14..31), transcribed from srsRAN_4G
                         pbch_nr.c pbch_nr_pbch_msg_pack (SFN MSBs are abar_1..abar_6). Copied only.
  CRC24C_POLY            0xB2B117 = D^24+D^23+D^21+D^20+D^17+D^15+D^13+D^12+D^8+D^4+D^2+D+1 (catalog nr_fr1_dl,
                         TS 38.212 5.1), register init 0, no reflection, no final XOR.
  N computation          TS 38.212 5.3.1 (n1 rule with E <= 9/8 2^(ceil(log2 E) - 1) and K/E < 9/16, R_min = 1/8,
                         n_min = 5): same rule in srsRAN_4G polar_code.c get_code_params and Sionna
                         Polar5GEncoder._init_rate_match.
  E < N frozen set       TS 38.212 5.3.1.2 / 5.4.1.1 pre-freezing: puncturing (K/E <= 7/16) freezes J(0..N-E-1)
                         and {0 .. ceil(3N/4 - E/2) - 1} if E >= 3N/4, else {0 .. ceil(9N/16 - E/4) - 1};
                         shortening freezes J(E..N-1). OpenAirInterface nr_polar_procedures.c
                         nr_polar_info_bit_pattern and Sionna Polar5GEncoder._init_rate_match agree on this;
                         srsRAN_4G polar_code.c freezes ONE more index ({0 .. 9N/16 - floor(E/4)}) in the
                         E < 3N/4 puncturing branch. The majority rule is used. Tested: with shortening the unsent
                         code bits are always 0. Bit selection for E < N (puncturing e_k = y_(k+N-E), shortening
                         e_k = y_k) as OAI nr_polar_rate_matching_pattern and Sionna.

  Channel interleaver     TS 38.212 5.4.1.3 triangle (T (T + 1) / 2 >= E, written by rows, read by columns), as
                         Sionna Polar5GEncoder.channel_interleaver; matches the Sionna reference vectors.

Speed (NVIDIA GB10, CuPy 14.3; batch of NR PBCH codewords, L = 8): CuPy about 19 ms for 64, 256 or 1024
codewords (kernel-launch bound: one pass over the ~200 visited tree nodes); NumPy about 7 ms for 64, 33 ms for
256, 105 ms for 1024. Encoding 256 codewords: 0.3 ms CuPy, 0.6 ms NumPy.

Not implemented
  * Parity-check bits (n_PC = 3, uplink UCI with 12 <= A <= 19, i.e. 18 <= K <= 25 at n_max = 10):
    NotImplementedError. Uplink code-block segmentation (A >= 1013) is not implemented either.
  * DCI specifics: the 24 leading ones in the CRC computation and the RNTI mask on the last 16 CRC bits (TS
    38.212 7.3.2). `polar_decode(..., check=)` takes the caller's own CRC test for that.
  * The PBCH scramblings (TS 38.212 7.1.2 and TS 38.211 7.3.3.1, they belong to the waveform file) and the MIB
    field parsing.
  * Decoder refinements: no fast special nodes beyond fully frozen sub-trees (rate-1, repetition and SPC
    nodes are walked down to their leaves), no early termination on the distributed CRC.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, NamedTuple

import numpy as np

from nacw.core.backend import xp_of
from nacw.core.fec.gf2 import _on_xp, crc_batch, crc_ok

# ============================================================================================ constants
CRC24C_POLY = 0xB2B117           # TS 38.212 5.1 gCRC24C(D), leading D^24 implied (catalog nr_fr1_dl)
CRC24C_WIDTH = 24
POLAR_N_MIN = 5                  # TS 38.212 5.3.1, n_min
POLAR_K_IL_MAX = 164             # TS 38.212 5.3.1.1, K_IL^max
PBCH_A = 32                      # TS 38.212 7.1.1: 24-bit BCCH-BCH message + 8 PHY bits
PBCH_K = PBCH_A + CRC24C_WIDTH   # 56
PBCH_E = 864                     # TS 38.212 7.1.5: 432 QPSK REs of one SS/PBCH block
PBCH_N_MAX = 9                   # downlink n_max
PBCH_N = 512                     # polar_mother_length(56, 864, 9)
KNOWN_BIT_LLR = 1.0e6            # LLR given to shortened (known-zero) code bits; also the input clip level


def _ro(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


# TS 38.212 Table 5.3.1.2-1 (Q_0^1023, ascending reliability). Cross-check: srsRAN_4G mother_code_10, 1024/1024.
NR_POLAR_Q_1024 = _ro(np.array([
    0, 1, 2, 4, 8, 16, 32, 3, 5, 64, 9, 6, 17, 10, 18, 128, 12, 33, 65, 20,
    256, 34, 24, 36, 7, 129, 66, 512, 11, 40, 68, 130, 19, 13, 48, 14, 72, 257, 21, 132,
    35, 258, 26, 513, 80, 37, 25, 22, 136, 260, 264, 38, 514, 96, 67, 41, 144, 28, 69, 42,
    516, 49, 74, 272, 160, 520, 288, 528, 192, 544, 70, 44, 131, 81, 50, 73, 15, 320, 133, 52,
    23, 134, 384, 76, 137, 82, 56, 27, 97, 39, 259, 84, 138, 145, 261, 29, 43, 98, 515, 88,
    140, 30, 146, 71, 262, 265, 161, 576, 45, 100, 640, 51, 148, 46, 75, 266, 273, 517, 104, 162,
    53, 193, 152, 77, 164, 768, 268, 274, 518, 54, 83, 57, 521, 112, 135, 78, 289, 194, 85, 276,
    522, 58, 168, 139, 99, 86, 60, 280, 89, 290, 529, 524, 196, 141, 101, 147, 176, 142, 530, 321,
    31, 200, 90, 545, 292, 322, 532, 263, 149, 102, 105, 304, 296, 163, 92, 47, 267, 385, 546, 324,
    208, 386, 150, 153, 165, 106, 55, 328, 536, 577, 548, 113, 154, 79, 269, 108, 578, 224, 166, 519,
    552, 195, 270, 641, 523, 275, 580, 291, 59, 169, 560, 114, 277, 156, 87, 197, 116, 170, 61, 531,
    525, 642, 281, 278, 526, 177, 293, 388, 91, 584, 769, 198, 172, 120, 201, 336, 62, 282, 143, 103,
    178, 294, 93, 644, 202, 592, 323, 392, 297, 770, 107, 180, 151, 209, 284, 648, 94, 204, 298, 400,
    608, 352, 325, 533, 155, 210, 305, 547, 300, 109, 184, 534, 537, 115, 167, 225, 326, 306, 772, 157,
    656, 329, 110, 117, 212, 171, 776, 330, 226, 549, 538, 387, 308, 216, 416, 271, 279, 158, 337, 550,
    672, 118, 332, 579, 540, 389, 173, 121, 553, 199, 784, 179, 228, 338, 312, 704, 390, 174, 554, 581,
    393, 283, 122, 448, 353, 561, 203, 63, 340, 394, 527, 582, 556, 181, 295, 285, 232, 124, 205, 182,
    643, 562, 286, 585, 299, 354, 211, 401, 185, 396, 344, 586, 645, 593, 535, 240, 206, 95, 327, 564,
    800, 402, 356, 307, 301, 417, 213, 568, 832, 588, 186, 646, 404, 227, 896, 594, 418, 302, 649, 771,
    360, 539, 111, 331, 214, 309, 188, 449, 217, 408, 609, 596, 551, 650, 229, 159, 420, 310, 541, 773,
    610, 657, 333, 119, 600, 339, 218, 368, 652, 230, 391, 313, 450, 542, 334, 233, 555, 774, 175, 123,
    658, 612, 341, 777, 220, 314, 424, 395, 673, 583, 355, 287, 183, 234, 125, 557, 660, 616, 342, 316,
    241, 778, 563, 345, 452, 397, 403, 207, 674, 558, 785, 432, 357, 187, 236, 664, 624, 587, 780, 705,
    126, 242, 565, 398, 346, 456, 358, 405, 303, 569, 244, 595, 189, 566, 676, 361, 706, 589, 215, 786,
    647, 348, 419, 406, 464, 680, 801, 362, 590, 409, 570, 788, 597, 572, 219, 311, 708, 598, 601, 651,
    421, 792, 802, 611, 602, 410, 231, 688, 653, 248, 369, 190, 364, 654, 659, 335, 480, 315, 221, 370,
    613, 422, 425, 451, 614, 543, 235, 412, 343, 372, 775, 317, 222, 426, 453, 237, 559, 833, 804, 712,
    834, 661, 808, 779, 617, 604, 433, 720, 816, 836, 347, 897, 243, 662, 454, 318, 675, 618, 898, 781,
    376, 428, 665, 736, 567, 840, 625, 238, 359, 457, 399, 787, 591, 678, 434, 677, 349, 245, 458, 666,
    620, 363, 127, 191, 782, 407, 436, 626, 571, 465, 681, 246, 707, 350, 599, 668, 790, 460, 249, 682,
    573, 411, 803, 789, 709, 365, 440, 628, 689, 374, 423, 466, 793, 250, 371, 481, 574, 413, 603, 366,
    468, 655, 900, 805, 615, 684, 710, 429, 794, 252, 373, 605, 848, 690, 713, 632, 482, 806, 427, 904,
    414, 223, 663, 692, 835, 619, 472, 455, 796, 809, 714, 721, 837, 716, 864, 810, 606, 912, 722, 696,
    377, 435, 817, 319, 621, 812, 484, 430, 838, 667, 488, 239, 378, 459, 622, 627, 437, 380, 818, 461,
    496, 669, 679, 724, 841, 629, 351, 467, 438, 737, 251, 462, 442, 441, 469, 247, 683, 842, 738, 899,
    670, 783, 849, 820, 728, 928, 791, 367, 901, 630, 685, 844, 633, 711, 253, 691, 824, 902, 686, 740,
    850, 375, 444, 470, 483, 415, 485, 905, 795, 473, 634, 744, 852, 960, 865, 693, 797, 906, 715, 807,
    474, 636, 694, 254, 717, 575, 913, 798, 811, 379, 697, 431, 607, 489, 866, 723, 486, 908, 718, 813,
    476, 856, 839, 725, 698, 914, 752, 868, 819, 814, 439, 929, 490, 623, 671, 739, 916, 463, 843, 381,
    497, 930, 821, 726, 961, 872, 492, 631, 729, 700, 443, 741, 845, 920, 382, 822, 851, 730, 498, 880,
    742, 445, 471, 635, 932, 687, 903, 825, 500, 846, 745, 826, 732, 446, 962, 936, 475, 853, 867, 637,
    907, 487, 695, 746, 828, 753, 854, 857, 504, 799, 255, 964, 909, 719, 477, 915, 638, 748, 944, 869,
    491, 699, 754, 858, 478, 968, 383, 910, 815, 976, 870, 917, 727, 493, 873, 701, 931, 756, 860, 499,
    731, 823, 922, 874, 918, 502, 933, 743, 760, 881, 494, 702, 921, 501, 876, 847, 992, 447, 733, 827,
    934, 882, 937, 963, 747, 505, 855, 924, 734, 829, 965, 938, 884, 506, 749, 945, 966, 755, 859, 940,
    830, 911, 871, 639, 888, 479, 946, 750, 969, 508, 861, 757, 970, 919, 875, 862, 758, 948, 977, 923,
    972, 761, 877, 952, 495, 703, 935, 978, 883, 762, 503, 925, 878, 735, 993, 885, 939, 994, 980, 926,
    764, 941, 967, 886, 831, 947, 507, 889, 984, 751, 942, 996, 971, 890, 509, 949, 973, 1000, 892, 950,
    863, 759, 1008, 510, 979, 953, 763, 974, 954, 879, 981, 982, 927, 995, 765, 956, 887, 985, 997, 986,
    943, 891, 998, 766, 511, 988, 1001, 951, 1002, 893, 975, 894, 1009, 955, 1004, 1010, 957, 983, 958, 987,
    1012, 999, 1016, 767, 989, 1003, 990, 1005, 959, 1011, 1013, 895, 1006, 1014, 1017, 1018, 991, 1020, 1007, 1015,
    1019, 1021, 1022, 1023,
], dtype=np.int64))

# TS 38.212 Table 5.4.1.1-1 (sub-block interleaver P(i)). Cross-check: srsRAN_4G blk_interleaver_5, Sionna.
NR_POLAR_SUBBLOCK_P = _ro(np.array([
    0, 1, 2, 4, 3, 5, 6, 7, 8, 16, 9, 17, 10, 18, 11, 19, 12, 20, 13, 21, 14, 22, 15, 23, 24, 25, 26, 28, 27, 29,
    30, 31], dtype=np.int64))

# TS 38.212 Table 5.3.1.1-1 (CRC interleaver Pi_IL^max(m), K_IL^max = 164). Cross-check: srsRAN_4G
# polar_interleaver.c polar_interleaver_pattern, Sionna Polar5GEncoder.input_interleaver.
NR_POLAR_CRC_IL_MAX = _ro(np.array([
    0, 2, 4, 7, 9, 14, 19, 20, 24, 25, 26, 28, 31, 34, 42, 45, 49, 50, 51, 53, 54, 56, 58, 59, 61, 62, 65, 66, 67,
    69, 70, 71, 72, 76, 77, 81, 82, 83, 87, 88, 89, 91, 93, 95, 98, 101, 104, 106, 108, 110, 111, 113, 115, 118,
    119, 120, 122, 123, 126, 127, 129, 132, 134, 138, 139, 140, 1, 3, 5, 8, 10, 15, 21, 27, 29, 32, 35, 43, 46,
    52, 55, 57, 60, 63, 68, 73, 78, 84, 90, 92, 94, 96, 99, 102, 105, 107, 109, 112, 114, 116, 121, 124, 128,
    130, 133, 135, 141, 6, 11, 16, 22, 30, 33, 36, 44, 47, 64, 74, 79, 85, 97, 100, 103, 117, 125, 131, 136, 142,
    12, 17, 23, 37, 48, 75, 80, 86, 137, 143, 13, 18, 38, 144, 39, 145, 40, 146, 41, 147, 148, 149, 150, 151, 152,
    153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163], dtype=np.int64))

# TS 38.212 Table 7.1.1-1 (PBCH payload interleaver G(j)), catalog nr_fr1_dl. Cross-check: srsRAN_4G pbch_nr.c G[].
NR_PBCH_PAYLOAD_G = _ro(np.array([
    16, 23, 18, 17, 8, 30, 10, 6, 24, 7, 0, 5, 3, 2, 1, 4, 9, 11, 12, 13, 14, 15, 19, 20, 21, 22, 25, 26, 27, 28,
    29, 31], dtype=np.int64))

# j of each generated payload bit abar_i (TS 38.212 7.1.1), transcribed from srsRAN_4G pbch_nr.c
# pbch_nr_pbch_msg_pack: abar_0 (message-type choice bit) -> 14; abar_1..6 (SFN 6 MSBs) -> 0..5; abar_7..23 (rest of
# the MIB) -> 15..31; abar_24..27 (SFN 4th..1st LSB) -> 6..9; abar_28 (half-frame bit) -> 10; abar_29..31 (SSB index
# bits 6..4 for L_max = 64, else k_SSB MSB and two reserved bits) -> 11..13.
NR_PBCH_J_OF_ABAR = _ro(np.array([14] + list(range(0, 6)) + list(range(15, 32)) + list(range(6, 10)) + [10]
                                 + list(range(11, 14)), dtype=np.int64))


# ============================================================================================ code construction
def polar_mother_length(K: int, E: int, n_max: int = 9, n_min: int = POLAR_N_MIN) -> int:
    """Mother code length N = 2^n of TS 38.212 5.3.1 for K bits (CRC included) rate-matched to E bits:
    n1 = ceil(log2 E) - 1 if E <= (9/8) 2^(ceil(log2 E) - 1) and K/E < 9/16, else ceil(log2 E);
    n2 = ceil(log2(K / R_min)), R_min = 1/8; n = max(min(n1, n2, n_max), n_min). (56, 864, 9) -> 512."""
    K, E = int(K), int(E)
    if K <= 0 or E <= 0:
        raise ValueError("K and E must be positive")
    e = (E - 1).bit_length()                       # ceil(log2 E)
    if e >= 1 and 8 * E <= 9 * (1 << (e - 1)) and 16 * K < 9 * E:
        n1 = e - 1
    else:
        n1 = e
    n2 = (8 * K - 1).bit_length()                  # ceil(log2(8 K))
    return 1 << max(min(n1, n2, int(n_max)), int(n_min))


def _check_q(Q) -> np.ndarray:
    q = np.asarray(Q).astype(np.int64).reshape(-1)
    n = q.size
    if n < 2 or n & (n - 1):
        raise ValueError("a reliability sequence has a power-of-two length")
    if not np.array_equal(np.sort(q), np.arange(n)):
        raise ValueError("a reliability sequence is a permutation of 0 .. Nmax-1")
    return q


def _q_key(Q):
    return None if Q is None else tuple(int(v) for v in _check_q(Q))


@lru_cache(maxsize=32)
def _reliability_host(N: int, q_key) -> np.ndarray:
    q = NR_POLAR_Q_1024 if q_key is None else np.asarray(q_key, dtype=np.int64)
    if N > q.size:
        raise ValueError(f"N = {N} exceeds the reliability sequence length {q.size}")
    return _ro(np.ascontiguousarray(q[q < N]))


def reliability_sequence(N: int, Q=None) -> np.ndarray:
    """Q_0^(N-1): the entries < N of the reliability sequence `Q` (default NR_POLAR_Q_1024), in the same order
    (ascending reliability). Host int64 (N,), read-only."""
    return _reliability_host(int(N), _q_key(Q))


@lru_cache(maxsize=32)
def subblock_interleaver_pattern(N: int) -> np.ndarray:
    """J(n), n = 0..N-1 (TS 38.212 5.4.1.1): J(n) = P(i) (N/32) + (n mod N/32), i = floor(32 n / N); y_n = d_J(n).
    Host int64 (N,), read-only. N is a power of two >= 32."""
    N = int(N)
    if N < 32 or N & (N - 1):
        raise ValueError("N must be a power of two >= 32")
    n = np.arange(N)
    s = N // 32
    return _ro(NR_POLAR_SUBBLOCK_P[(32 * n) // N] * s + n % s)


@lru_cache(maxsize=256)
def crc_interleaver_pattern(K: int) -> np.ndarray:
    """pi(k), k = 0..K-1 (TS 38.212 5.3.1.1, I_IL = 1): the entries Pi_IL^max(m) >= 164 - K in table order, minus
    164 - K; c'_k = c_pi(k). Host int64 (K,), read-only. K <= 164."""
    K = int(K)
    if not 0 < K <= POLAR_K_IL_MAX:
        raise ValueError(f"the CRC interleaver is defined for 0 < K <= {POLAR_K_IL_MAX}")
    off = POLAR_K_IL_MAX - K
    p = NR_POLAR_CRC_IL_MAX
    return _ro(p[p >= off] - off)


def _ceil_div(a: int, b: int) -> int:
    return -((-a) // b)


def _rm_mode(K: int, E: int, N: int) -> str:
    if E >= N:
        return "repetition"
    return "puncturing" if 16 * K <= 7 * E else "shortening"


@lru_cache(maxsize=64)
def _info_host(K: int, E: int, N: int, q_key) -> np.ndarray:
    qn = _reliability_host(N, q_key)
    mode = _rm_mode(K, E, N)
    pre = np.zeros(N, dtype=bool)
    if mode != "repetition":
        J = subblock_interleaver_pattern(N)
        if mode == "puncturing":
            pre[J[:N - E]] = True
            t = _ceil_div(3 * N - 2 * E, 4) if 4 * E >= 3 * N else _ceil_div(9 * N - 4 * E, 16)
            pre[:max(t, 0)] = True
        else:
            pre[J[E:]] = True
    cand = qn[~pre[qn]]
    if cand.size < K:
        raise ValueError(f"only {cand.size} unfrozen positions for K = {K} (N = {N}, E = {E})")
    return _ro(np.sort(cand[cand.size - K:]))


def polar_info_positions(K: int, E: int, N: int, Q=None, n_pc: int = 0) -> np.ndarray:
    """Information set Q_I^N of TS 38.212 5.3.1.2 (sorted ascending, host int64 (K,)): the K most reliable indices
    of Q_0^(N-1) after the rate-matching pre-freezing of 5.4.1.1 (none when E >= N). u_n on these positions take
    c'_0, c'_1, ... in increasing n. n_pc != 0 (parity-check bits) is not implemented."""
    if n_pc:
        raise NotImplementedError("polar parity-check bits (n_PC > 0, uplink UCI 12 <= A <= 19) are not implemented")
    return _info_host(int(K), int(E), int(N), _q_key(Q))


@dataclass(frozen=True, eq=False)
class PolarCode:
    """One (K, E) configuration: N, the information set and every index map, host arrays (read-only)."""
    K: int
    E: int
    N: int
    n_max: int
    i_il: bool
    i_bil: bool
    mode: str                      # "repetition" | "puncturing" | "shortening"
    info: np.ndarray               # (K,) information positions, ascending
    frozen: np.ndarray             # (N,) bool
    pi: np.ndarray | None          # (K,) CRC interleaver c'_k = c_pi(k), None when I_IL = 0
    pi_inv: np.ndarray | None      # (K,) c = c'[pi_inv]
    J: np.ndarray                  # (N,) sub-block interleaver y_n = d_J(n)
    rm: np.ndarray                 # (E,) e_k = d_rm(k) (sub-block interleaver and bit selection together)
    ch: np.ndarray | None          # (E,) channel interleaver f_k = e_ch(k), None when I_BIL = 0
    tx: np.ndarray                 # (E,) transmitted bit k = d_tx(k) (rm, then ch when I_BIL = 1)
    info_count: tuple = field(repr=False, default=())   # prefix counts of information positions (N + 1)
    _dev: dict = field(default_factory=dict, repr=False, compare=False)

    def on(self, name: str, xp):
        """Host table `name` in namespace `xp` (device copy cached on this object)."""
        host = getattr(self, name)
        if xp is np:
            return host
        k = (name, xp.cuda.Device().id)
        a = self._dev.get(k)
        if a is None:
            a = self._dev[k] = xp.asarray(host)
        return a


@lru_cache(maxsize=64)
def _code_host(K: int, E: int, n_max: int, i_il: bool, i_bil: bool, q_key) -> PolarCode:
    if n_max >= 10 and 18 <= K <= 25:
        raise NotImplementedError("uplink polar with parity-check bits (n_PC = 3, 18 <= K <= 25, TS 38.212 "
                                  "6.3.1.3.1) is not implemented")
    if E > 8192:
        raise ValueError("E <= 8192 (TS 38.212 5.4.1)")
    if K >= E:
        raise ValueError(f"need K < E (K = {K}, E = {E})")
    N = polar_mother_length(K, E, n_max)
    if K >= N:
        raise ValueError(f"need K < N (K = {K}, N = {N})")
    info = _info_host(K, E, N, q_key)
    frozen = np.ones(N, dtype=bool)
    frozen[info] = False
    pi = pi_inv = None
    if i_il:
        pi = crc_interleaver_pattern(K)
        pi_inv = np.empty(K, dtype=np.int64)
        pi_inv[pi] = np.arange(K)
        _ro(pi_inv)
    J = subblock_interleaver_pattern(N)
    mode = _rm_mode(K, E, N)
    rm = _rm_index_host(K, E, N)
    ch = channel_interleaver_pattern(E) if i_bil else None
    tx = _ro(np.ascontiguousarray(rm[ch])) if i_bil else rm
    cnt = np.concatenate([[0], np.cumsum(~frozen)])
    return PolarCode(K=K, E=E, N=N, n_max=int(n_max), i_il=bool(i_il), i_bil=bool(i_bil), mode=mode, info=info,
                     frozen=_ro(frozen), pi=pi, pi_inv=pi_inv, J=J, rm=rm, ch=ch, tx=tx,
                     info_count=tuple(int(v) for v in cnt))


def polar_code(K: int, E: int, n_max: int = 9, i_il: bool = True, i_bil: bool = False, Q=None) -> PolarCode:
    """The `PolarCode` for K bits (CRC included) rate-matched to E bits (cached). Downlink (PBCH, DCI): n_max = 9,
    i_il = True, i_bil = False. Uplink UCI: n_max = 10, i_il = False, i_bil = True."""
    return _code_host(int(K), int(E), int(n_max), bool(i_il), bool(i_bil), _q_key(Q))


@lru_cache(maxsize=64)
def channel_interleaver_pattern(E: int) -> np.ndarray:
    """Triangular channel interleaver of TS 38.212 5.4.1.3 (I_BIL = 1): f_k = e_ch(k). T is the smallest integer
    with T (T + 1) / 2 >= E; e is written row by row into a triangle (row i has T - i cells, cells past E are
    NULL) and read column by column, skipping NULLs. Host int64 (E,), read-only."""
    E = int(E)
    if E <= 0:
        raise ValueError("E must be positive")
    T = 1
    while T * (T + 1) // 2 < E:
        T += 1
    i, j = np.meshgrid(np.arange(T), np.arange(T), indexing="ij")
    tri = j < T - i                                   # the cells of the triangle
    k_of = np.full((T, T), -1, dtype=np.int64)
    k_of[tri] = np.arange(int(tri.sum()))             # row-major write index (boolean mask is row-major)
    col = k_of.T[tri.T]                               # column-major read of the same cells
    return _ro(np.ascontiguousarray(col[col < E]))


# ============================================================================================ bit-level blocks
def _take(x, idx_host: np.ndarray, xp, key: tuple):
    """x[..., idx] with the host index table copied to the device once (gf2's device cache)."""
    return x[..., _on_xp(idx_host, xp, ("nr_polar",) + key)]


def crc24c_attach(a):
    """a (..., A) 0/1 -> c (..., A + 24) uint8: a followed by its CRC-24C parity p_0..p_23 (MSB first, register
    init 0; TS 38.212 5.1). One `gf2.crc_batch` product for the whole batch."""
    xp = xp_of(a)
    a = a.astype(xp.uint8)
    return xp.concatenate([a, crc_batch(a, CRC24C_POLY, CRC24C_WIDTH)], axis=-1)


def crc24c_ok(c):
    """True where c (..., A + 24) = payload followed by a consistent CRC-24C: -> bool (...). One gf2 product."""
    return crc_ok(c, c.shape[-1] - CRC24C_WIDTH, CRC24C_POLY, CRC24C_WIDTH)


def crc_interleave(c):
    """CRC interleaver of TS 38.212 5.3.1.1 along the last axis (K = c.shape[-1] <= 164): c'_k = c_pi(k). Works on
    bits or on soft values."""
    xp = xp_of(c)
    return _take(c, crc_interleaver_pattern(c.shape[-1]), xp, ("pi", c.shape[-1]))


def crc_deinterleave(cp_):
    """Inverse of `crc_interleave`: c_pi(k) = c'_k."""
    xp = xp_of(cp_)
    K = cp_.shape[-1]
    return _take(cp_, _crc_inv_host(K), xp, ("pi_inv", K))


@lru_cache(maxsize=256)
def _crc_inv_host(K: int) -> np.ndarray:
    pi = crc_interleaver_pattern(K)
    inv = np.empty(K, dtype=np.int64)
    inv[pi] = np.arange(K)
    return _ro(inv)


@lru_cache(maxsize=32)
def _subblock_inv_host(N: int) -> np.ndarray:
    J = subblock_interleaver_pattern(N)
    inv = np.empty(N, dtype=np.int64)
    inv[J] = np.arange(N)
    return _ro(inv)


@lru_cache(maxsize=64)
def _channel_inv_host(E: int) -> np.ndarray:
    ch = channel_interleaver_pattern(E)
    inv = np.empty(E, dtype=np.int64)
    inv[ch] = np.arange(E)
    return _ro(inv)


def channel_interleave(e):
    """Channel interleaver of TS 38.212 5.4.1.3 along the last axis (uplink, I_BIL = 1): f_k = e_ch(k)."""
    xp = xp_of(e)
    return _take(e, channel_interleaver_pattern(e.shape[-1]), xp, ("ch", e.shape[-1]))


def channel_deinterleave(f):
    """Inverse of `channel_interleave` (bits or soft values)."""
    xp = xp_of(f)
    return _take(f, _channel_inv_host(f.shape[-1]), xp, ("ch_inv", f.shape[-1]))


def subblock_interleave(d):
    """Sub-block interleaver of TS 38.212 5.4.1.1 along the last axis: y_n = d_J(n), N = d.shape[-1]."""
    xp = xp_of(d)
    return _take(d, subblock_interleaver_pattern(d.shape[-1]), xp, ("J", d.shape[-1]))


def subblock_deinterleave(y):
    """Inverse of `subblock_interleave` (bits or soft values): d_J(n) = y_n."""
    xp = xp_of(y)
    return _take(y, _subblock_inv_host(y.shape[-1]), xp, ("J_inv", y.shape[-1]))


def polar_transform(u):
    """d = u G_N mod 2 along the last axis (N a power of two), G_N = [[1, 0], [1, 1]]^(kron n), no bit reversal:
    log2(N) vectorised butterfly stages. Its own inverse. (..., N) 0/1 -> (..., N) uint8 (a new array)."""
    xp = xp_of(u)
    N = u.shape[-1]
    if N < 1 or N & (N - 1):
        raise ValueError("the polar transform needs a power-of-two length")
    lead = u.shape[:-1]
    x = u.astype(xp.uint8, copy=True)
    h = 1
    while h < N:
        v = x.reshape(lead + (N // (2 * h), 2, h))
        v[..., 0, :] ^= v[..., 1, :]
        h *= 2
    return x


def rate_match(d, K: int, E: int):
    """Sub-block interleaver and bit selection of TS 38.212 5.4.1 (I_BIL = 0): d (..., N) -> e (..., E).
    E >= N: e_k = y_(k mod N); E < N: puncturing (K/E <= 7/16) e_k = y_(k + N - E), else shortening e_k = y_k."""
    xp = xp_of(d)
    N = d.shape[-1]
    return _take(d, _rm_index_host(int(K), int(E), int(N)), xp, ("rm", int(K), int(E), int(N)))


@lru_cache(maxsize=64)
def _rm_index_host(K: int, E: int, N: int) -> np.ndarray:
    J = subblock_interleaver_pattern(N)
    mode = _rm_mode(K, E, N)
    k = np.arange(E)
    sel = k % N if mode == "repetition" else (k + N - E if mode == "puncturing" else k)
    return _ro(np.ascontiguousarray(J[sel]))


def rate_recover(llr, K: int, N: int, known_llr: float = KNOWN_BIT_LLR):
    """Inverse of `rate_match` for LLRs: (..., E) -> (..., N) float32 on the polar-encoder output d. Repetition:
    the LLRs of the copies of each y_n are summed (in transmission order); puncturing: unsent y get LLR 0;
    shortening: unsent y are known zeros and get +known_llr. Then the sub-block interleaver is undone."""
    xp = xp_of(llr)
    x = llr.astype(xp.float32)
    E = x.shape[-1]
    lead = x.shape[:-1]
    mode = _rm_mode(int(K), E, int(N))
    if mode == "repetition":
        R = -(-E // N)
        if R * N != E:
            x = xp.concatenate([x, xp.zeros(lead + (R * N - E,), dtype=xp.float32)], axis=-1)
        x = x.reshape(lead + (R, N))
        y = x[..., 0, :]
        for r in range(1, R):                      # fixed order: identical sums on NumPy and CuPy
            y = y + x[..., r, :]
    elif mode == "puncturing":
        y = xp.concatenate([xp.zeros(lead + (N - E,), dtype=xp.float32), x], axis=-1)
    else:
        y = xp.concatenate([x, xp.full(lead + (N - E,), known_llr, dtype=xp.float32)], axis=-1)
    return subblock_deinterleave(xp.ascontiguousarray(y))


# ============================================================================================ encoder
def polar_encode(c, E: int, n_max: int = 9, i_il: bool = True, i_bil: bool = False, Q=None):
    """Polar encoding and rate matching of TS 38.212 5.3.1 / 5.4.1 (n_PC = 0): c (..., K) 0/1, the CRC-attached
    block (c_0 first), -> (..., E) uint8. CRC interleaver (i_il), information set for (K, E, N), u G_N, sub-block
    interleaver, bit selection, channel interleaver (i_bil)."""
    xp = xp_of(c)
    K = c.shape[-1]
    code = polar_code(K, E, n_max, i_il, i_bil, Q)
    c = c.astype(xp.uint8)
    if i_il:
        c = c[..., code.on("pi", xp)]
    u = xp.zeros(c.shape[:-1] + (code.N,), dtype=xp.uint8)
    u[..., code.on("info", xp)] = c
    d = polar_transform(u)
    return d[..., code.on("tx", xp)]


def encode_pbch(a):
    """NR PBCH channel coding (TS 38.212 7.1.3-7.1.5): a (..., 32) payload bits (after the 7.1.1 G(j) interleaver
    and the 7.1.2 scrambling) -> (..., 864) uint8: CRC-24C, CRC interleaver, polar (512, 56), rate matching. The
    TS 38.211 7.3.3.1 bit scrambling and the QPSK mapping come after (waveform file)."""
    if a.shape[-1] != PBCH_A:
        raise ValueError(f"the PBCH payload has {PBCH_A} bits")
    return polar_encode(crc24c_attach(a), PBCH_E, PBCH_N_MAX, True)


# ============================================================================================ PBCH payload helpers
@lru_cache(maxsize=4)
def _pbch_perm_host(abar: bool) -> tuple[np.ndarray, np.ndarray]:
    G = NR_PBCH_PAYLOAD_G
    src = np.empty(32, dtype=np.int64)          # a'_m = x_src[m]
    if abar:
        src[G[NR_PBCH_J_OF_ABAR]] = np.arange(32)   # a'_G(j(i)) = abar_i
    else:
        src[G] = np.arange(32)                       # a'_G(j) = a_j
    inv = np.empty(32, dtype=np.int64)
    inv[src] = np.arange(32)
    return _ro(src), _ro(inv)


def pbch_payload_interleave(a, abar_order: bool = False):
    """PBCH payload interleaver (TS 38.212 7.1.1): a'_G(j) = a_j along the last axis (32). With abar_order=True the
    input is the payload in generation order abar_0..abar_31 (24 BCCH-BCH bits, SFN 4th..1st LSB, half-frame bit,
    3 SSB bits) and each abar_i goes to j = NR_PBCH_J_OF_ABAR[i] first."""
    xp = xp_of(a)
    if a.shape[-1] != 32:
        raise ValueError("the PBCH payload has 32 bits")
    return _take(a, _pbch_perm_host(bool(abar_order))[0], xp, ("pbch_il", bool(abar_order)))


def pbch_payload_deinterleave(ap, abar_order: bool = False):
    """Inverse of `pbch_payload_interleave`: a' (..., 32) -> a_j (or abar_i with abar_order=True)."""
    xp = xp_of(ap)
    if ap.shape[-1] != 32:
        raise ValueError("the PBCH payload has 32 bits")
    return _take(ap, _pbch_perm_host(bool(abar_order))[1], xp, ("pbch_dil", bool(abar_order)))


# ============================================================================================ SCL decoder
_F_K = None
_G_K = None
_PEN_K = None


def _gpu_kernels():
    global _F_K, _G_K, _PEN_K
    if _F_K is None:
        import cupy as cp
        _F_K = cp.ElementwiseKernel(
            "float32 a, float32 b", "float32 y",
            "float m = fminf(fabsf(a), fabsf(b)); y = ((a < 0.0f) != (b < 0.0f)) ? -m : m;", "nacw_polar_f")
        _G_K = cp.ElementwiseKernel(
            "float32 a, float32 b, uint8 u", "float32 y", "y = u ? b - a : b + a;", "nacw_polar_g")
        _PEN_K = cp.ReductionKernel(
            "float32 x", "float32 y", "x < 0.0f ? -x : 0.0f", "a + b", "y = a", "0.0f", "nacw_polar_pen0")
    return _F_K, _G_K, _PEN_K


class _SCL:
    """State of one batched SC-list run: path metrics (B, L) and the code tree walk (recursive, frozen-aware)."""

    def __init__(self, xp, B: int, L: int, cnt: tuple):
        self.xp = xp
        self.L = L
        self.cnt = cnt
        self.rows = xp.arange(B)[:, None]
        pm = xp.zeros((B, L), dtype=xp.float32)
        if L > 1:
            pm[:, 1:] = xp.inf                    # one live path at the start
        self.pm = pm
        self.cand_idx = xp.broadcast_to(xp.arange(2 * L, dtype=xp.int64), (B, 2 * L))
        self.tri = xp.tril(xp.ones((2 * L, 2 * L), dtype=bool), -1)   # [j, k] = k < j
        self.gpu = xp is not np
        if self.gpu:
            self.kf, self.kg, self.kpen = _gpu_kernels()

    # ---- min-sum primitives
    def f(self, a, b):
        if self.gpu:
            return self.kf(a, b)
        m = np.minimum(np.abs(a), np.abs(b))
        return np.where((a < 0) != (b < 0), -m, m)

    def g(self, a, b, u):
        if self.gpu:
            return self.kg(a, b, u)
        return b + np.where(u.astype(bool), -a, a)

    def pen0(self, alpha):
        if self.gpu:
            return self.kpen(alpha, axis=-1)
        return np.maximum(-alpha, 0).sum(axis=-1, dtype=np.float32)

    # ---- tree walk
    def node(self, alpha, lo: int, M: int):
        """alpha (B, 1 or L, M) LLRs of the sub-code on leaves lo..lo+M-1, in the current path order. Returns
        (beta, perm): beta (B, L, M) uint8 partial sums (None for a frozen sub-tree, all zero) in the path order
        at return, perm (B, L) the path each returned path came from (None: unchanged)."""
        n_info = self.cnt[lo + M] - self.cnt[lo]
        if n_info == 0:
            self.pm = self.pm + self.pen0(alpha)
            return None, None
        if M == 1:
            return self.leaf(alpha[..., 0])
        xp = self.xp
        h = M >> 1
        beta_l, p1 = self.node(self.f(alpha[..., :h], alpha[..., h:]), lo, h)
        if p1 is not None and alpha.shape[1] > 1:
            alpha = alpha[self.rows, p1]
        a1, a2 = alpha[..., :h], alpha[..., h:]
        ar = a1 + a2 if beta_l is None else self.g(a1, a2, beta_l)
        beta_r, p2 = self.node(ar, lo + h, h)
        if p2 is not None and beta_l is not None:
            beta_l = beta_l[self.rows, p2]
        if beta_l is None:
            beta = xp.concatenate([beta_r, beta_r], axis=-1)
        elif beta_r is None:
            beta = xp.concatenate([beta_l, xp.zeros_like(beta_l)], axis=-1)
        else:
            beta = xp.concatenate([beta_l ^ beta_r, beta_r], axis=-1)
        if p1 is None:
            perm = p2
        elif p2 is None:
            perm = p1
        else:
            perm = p1[self.rows, p2]
        return beta, perm

    def leaf(self, a):
        """Information bit with LLR a (B, 1 or L): 2L candidates, keep the L best."""
        xp = self.xp
        pm = self.pm
        B, L = pm.shape
        cand = xp.stack([pm + xp.maximum(-a, 0), pm + xp.maximum(a, 0)], axis=-1).reshape(B, 2 * L)
        c1 = cand[:, :, None]
        c2 = cand[:, None, :]
        before = (c2 < c1) | ((c2 == c1) & self.tri)          # candidate k ranks before candidate j
        rank = before.sum(axis=-1)                            # a permutation of 0..2L-1 per row
        order = xp.empty((B, 2 * L), dtype=xp.int64)
        order[self.rows, rank] = self.cand_idx
        idx = order[:, :L]
        self.pm = xp.take_along_axis(cand, idx, axis=1)
        return (idx & 1).astype(xp.uint8)[..., None], idx >> 1


class PolarDecoded(NamedTuple):
    bits: object      # (..., K - n_crc) uint8 decoded payload (c_0 ..), the best CRC-passing path when ok
    ok: object        # (...,) bool: some surviving path passed the check
    metric: object    # (...,) float32 path metric of the returned path (0 = every decision agreed with its LLR)


def _scl_candidates(llr_d, code: PolarCode, L: int):
    """llr_d (B, N) float32 -> c (B, L, K) uint8 candidate blocks (CRC de-interleaved), pm (B, L) float32."""
    xp = xp_of(llr_d)
    B = llr_d.shape[0]
    st = _SCL(xp, B, L, code.info_count)
    beta, _ = st.node(llr_d[:, None, :], 0, code.N)
    u = polar_transform(beta)                                  # G_N is an involution: u from the codeword
    c = u[..., code.on("info", xp)]
    if code.i_il:
        c = c[..., code.on("pi_inv", xp)]
    return c, st.pm


def polar_decode(llr, K: int, n_max: int = 9, L: int = 8, i_il: bool = True, i_bil: bool = False, Q=None,
                 check: Callable | None = None, n_crc: int = CRC24C_WIDTH) -> PolarDecoded:
    """CRC-aided SC-list decoding of TS 38.212 polar codewords: llr (..., E) float32 (LLR = log P(0)/P(1), after
    any descrambling) -> PolarDecoded(bits (..., K - n_crc) uint8, ok (...,) bool, metric (...,) float32).
    `check(c)` maps candidate blocks c (..., K) uint8 (c_0 first, CRC de-interleaved) to bool (...); the default
    is a plain CRC-24C over K - 24 payload bits (PBCH). The L survivors of every row are checked in one call."""
    xp = xp_of(llr)
    E = llr.shape[-1]
    L = int(L)
    if L < 1:
        raise ValueError("L >= 1")
    code = polar_code(K, E, n_max, i_il, i_bil, Q)
    lead = llr.shape[:-1]
    x = llr.reshape(-1, E).astype(xp.float32)
    x = xp.where(xp.isnan(x), xp.float32(0), xp.clip(x, -KNOWN_BIT_LLR, KNOWN_BIT_LLR))
    if i_bil:
        x = channel_deinterleave(x)
    B = x.shape[0]
    A = K - int(n_crc)
    if B == 0:
        return PolarDecoded(xp.zeros(lead + (A,), dtype=xp.uint8), xp.zeros(lead, dtype=bool),
                            xp.zeros(lead, dtype=xp.float32))
    c, pm = _scl_candidates(rate_recover(x, K, code.N), code, L)
    ok = (crc24c_ok(c) if check is None else check(c)).astype(bool)
    good = ok & xp.isfinite(pm)
    any_ok = good.any(axis=-1)
    best_ok = xp.argmin(xp.where(good, pm, xp.float32(xp.inf)), axis=-1)
    sel = xp.where(any_ok, best_ok, xp.argmin(pm, axis=-1))
    r = xp.arange(B)
    bits = c[r, sel, :A]
    metric = pm[r, sel]
    return PolarDecoded(bits.reshape(lead + (A,)), any_ok.reshape(lead), metric.reshape(lead))


def decode_pbch(llr, L: int = 8) -> PolarDecoded:
    """NR PBCH decoding (inverse of `encode_pbch`): llr (..., 864) float32, after undoing the TS 38.211 7.3.3.1
    bit scrambling (flip the LLR sign where c(i) = 1), -> PolarDecoded(bits (..., 32), ok, metric); ok means the
    CRC-24C passed. `bits` are still 7.1.2-scrambled: descramble, then `pbch_payload_deinterleave`."""
    if llr.shape[-1] != PBCH_E:
        raise ValueError(f"the PBCH carries {PBCH_E} coded bits")
    return polar_decode(llr, PBCH_K, PBCH_N_MAX, L, True)


__all__ = ["CRC24C_POLY", "CRC24C_WIDTH", "PBCH_A", "PBCH_K", "PBCH_E", "PBCH_N", "PBCH_N_MAX", "KNOWN_BIT_LLR",
           "NR_POLAR_Q_1024", "NR_POLAR_SUBBLOCK_P", "NR_POLAR_CRC_IL_MAX", "NR_PBCH_PAYLOAD_G", "NR_PBCH_J_OF_ABAR",
           "polar_mother_length", "reliability_sequence", "subblock_interleaver_pattern", "crc_interleaver_pattern",
           "channel_interleaver_pattern", "polar_info_positions", "PolarCode", "polar_code", "crc24c_attach",
           "crc24c_ok", "crc_interleave", "crc_deinterleave", "channel_interleave", "channel_deinterleave",
           "subblock_interleave", "subblock_deinterleave", "polar_transform", "rate_match", "rate_recover",
           "polar_encode", "encode_pbch", "pbch_payload_interleave", "pbch_payload_deinterleave", "PolarDecoded",
           "polar_decode", "decode_pbch"]
