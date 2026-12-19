import FormalConjecturesForMathlib.Data.Nat.Full

namespace Erdos366Finite

set_option maxRecDepth 12000
set_option maxHeartbeats 2000000

-- A prime that divides m to exponent 1 or 2 disproves cubefullness.
private def badFactor (m p : Nat) : Bool :=
  decide (m % p = 0) && decide (m % (p^3) ≠ 0)

private theorem badFactor_false {m p : Nat} (hm : 0 < m) (hf : Nat.Full 3 m)
    (hp : p.Prime) : badFactor m p = false := by
  by_cases hd : p ∣ m
  · have hd3 := hf p (Nat.mem_primeFactors.mpr ⟨hp, hd, Nat.ne_of_gt hm⟩)
    simp [badFactor, Nat.mod_eq_zero_of_dvd hd3]
  · have hmod : m % p ≠ 0 := fun h => hd (Nat.dvd_of_mod_eq_zero h)
    simp [badFactor, hmod]

-- It is enough to test this finite list of primes. Coverage is checked below.
private def primes : List Nat :=
  [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 47, 43, 41, 53, 59, 71, 73, 61, 83, 67, 79, 89,
   103, 97, 109, 101, 107, 139, 181, 149, 151, 229, 113, 127, 131, 163, 227, 191, 157, 167, 223,
   179, 193, 239, 173, 137, 257, 277, 347, 199, 233, 271, 397, 263, 313, 317, 331, 349, 373, 431,
   613, 269, 353, 359, 367, 443, 461, 617, 757, 853, 1493, 211, 251, 383, 401, 419, 421, 433, 439,
   449, 463, 487, 571, 587, 619, 691, 809, 857, 859, 863, 907, 941, 1033, 1151, 1187, 1277, 1297,
   1361, 1423, 1459, 1549, 1553, 1619, 1621, 1867, 2339, 2927, 3121, 3581, 4001, 197, 241, 281,
   307, 337, 379, 409, 457, 479, 491, 503, 521, 523, 541, 599, 647, 659, 673, 677, 709, 719, 743,
   751, 821, 911, 929, 937, 947, 953, 967, 977, 1021, 1031, 1039, 1087, 1097, 1181, 1193, 1237,
   1259, 1291, 1367, 1409, 1499, 1511, 1531, 1559, 1571, 1609, 1699, 1733, 1747, 1801, 1823, 1879,
   1889, 1973, 1979, 1999, 2027, 2029, 2069, 2081, 2113, 2179, 2207, 2239, 2251, 2309, 2411, 2437,
   2531, 2549, 2579, 2591, 2593, 2609, 2621, 2699, 2749, 2789, 2791, 2801, 2857, 2909, 2963, 2969,
   2971, 3001, 3011, 3019, 3119, 3187, 3209, 3299, 3301, 3347, 3457, 3461, 3467, 3547, 3583, 3613,
   3691, 3733, 3767, 4073, 4111, 4153, 4391, 4517, 5011, 5147, 5189, 5237, 5449, 5791, 6089, 6151,
   9103, 9377, 10979, 11519, 11863, 11897, 12491, 283, 467, 547, 557, 563, 577, 593, 601, 607,
   631, 641, 643, 653, 683, 701, 727, 739, 787, 811, 823, 829, 839, 877, 881, 887, 919, 971, 983,
   991, 997, 1009, 1019, 1049, 1091, 1093, 1123, 1163, 1201, 1217, 1229, 1231, 1279, 1283, 1289,
   1303, 1307, 1319, 1321, 1327, 1381, 1429, 1433, 1439, 1451, 1453, 1471, 1543, 1567, 1579, 1601,
   1657, 1667, 1669, 1697, 1721, 1741, 1759, 1777, 1787, 1811, 1831, 1861, 1871, 1873, 1877, 1949,
   1951, 1987, 2011, 2083, 2087, 2099, 2111, 2129, 2131, 2153, 2161, 2203, 2213, 2221, 2243, 2281,
   2311, 2341, 2393, 2417, 2423, 2447, 2459, 2473, 2477, 2503, 2521, 2551, 2659, 2671, 2683, 2707,
   2711, 2719, 2741, 2767, 2797, 2833, 2837, 2843, 2851, 2887, 2897, 2903, 2939, 2953, 2999, 3023,
   3037, 3041, 3049, 3061, 3067, 3079, 3089, 3109, 3137, 3163, 3167, 3181, 3217, 3307, 3329, 3331,
   3361, 3391, 3469, 3511, 3527, 3533, 3557, 3593, 3607, 3637, 3659, 3673, 3677, 3709, 3719, 3761,
   3793, 3797, 3823, 3847, 3851, 3889, 3917, 3931, 3943, 3967, 3989, 4007, 4019, 4027, 4049, 4051,
   4079, 4139, 4201, 4219, 4273, 4289, 4327, 4363, 4397, 4423, 4441, 4447, 4483, 4493, 4519, 4523,
   4561, 4583, 4597, 4637, 4643, 4649, 4663, 4691, 4723, 4729, 4799, 4877, 4889, 4933, 4943, 4951,
   4993, 4999, 5021, 5023, 5059, 5077, 5087, 5113, 5231, 5233, 5261, 5279, 5297, 5309, 5381, 5393,
   5437, 5443, 5477, 5521, 5531, 5563, 5581, 5591, 5623, 5641, 5647, 5657, 5669, 5717, 5743, 5807,
   5821, 5843, 5851, 5861, 5867, 5879, 5897, 5903, 5927, 5939, 5953, 5987, 6053, 6067, 6073, 6101,
   6133, 6211, 6229, 6269, 6359, 6379, 6449, 6451, 6491, 6569, 6571, 6619, 6691, 6701, 6703, 6737,
   6823, 6827, 6829, 6841, 6911, 6917, 6959, 6977, 6991, 7001, 7039, 7079, 7109, 7159, 7211, 7219,
   7243, 7247, 7321, 7459, 7577, 7591, 7741, 7757, 7759, 7789, 7829, 7873, 7879, 7919, 7933, 7951,
   7963, 8069, 8117, 8161, 8191, 8263, 8293, 8297, 8429, 8431, 8447, 8539, 8597, 8599, 8629, 8641,
   8699, 8731, 8741, 8803, 8807, 8849, 8867, 8893, 8941, 8999, 9011, 9013, 9091, 9109, 9133, 9209,
   9311, 9319, 9341, 9403, 9419, 9421, 9439, 9461, 9463, 9479, 9587, 9631, 9649, 9677, 9679, 9689,
   9733, 9767, 9811, 9839, 9851, 9857, 9883, 9929, 10009, 10061, 10067, 10169, 10211, 10243,
   10259, 10273, 10321, 10369, 10427, 10429, 10531, 10589, 10601, 10607, 10631, 10663, 10729,
   10781, 10789, 10903, 10939, 10993, 11059, 11083, 11113, 11117, 11119, 11159, 11177, 11251,
   11261, 11329, 11353, 11399, 11447, 11657, 11701, 11831, 11909, 11923, 11941, 12041, 12107,
   12119, 12163, 12197, 12211, 12241, 12251, 12301, 12377, 12421, 12437, 12451, 12479, 15551,
   16001, 17497, 19207, 23327, 27647, 35153, 49999, 52489, 54001, 62207, 65537, 76831, 78607,
   79999, 81001]

private def trialPrime (p : Nat) : Bool :=
  decide (2 ≤ p) && (List.range (p.sqrt + 1)).all
    (fun m => decide (m < 2) || decide (p % m ≠ 0))

private theorem trialPrime_sound (p : Nat) (h : trialPrime p = true) : p.Prime := by
  obtain ⟨h₂, ht⟩ := Bool.and_eq_true_iff.mp h
  refine Nat.prime_def_le_sqrt.mpr ⟨of_decide_eq_true h₂, ?_⟩
  intro m hm hlim hd
  have hm' : m ∈ List.range (p.sqrt+1) := List.mem_range.mpr (by omega)
  have ht' := List.all_eq_true.mp ht m hm'
  simp [Nat.not_lt.mpr hm, Nat.mod_eq_zero_of_dvd hd] at ht'

private theorem primes_ok : primes.all trialPrime = true := by decide +kernel

private def excluded (n : Nat) : Bool :=
  decide (100000 < n) || primes.any (fun p => badFactor n p || badFactor (n+1) p)

-- A balanced interval traversal keeps kernel reduction depth logarithmic.
private def block : Nat → Nat → Bool
  | 0, lo => excluded lo
  | k+1, lo => block k lo && block k (lo + 2^k)

private theorem block_sound (k lo n : Nat) (hl : lo ≤ n) (hr : n < lo + 2^k)
    (h : block k lo = true) : excluded n = true := by
  induction k generalizing lo with
  | zero =>
    simp only [Nat.pow_zero] at hr
    have he : lo = n := by omega
    exact he ▸ h
  | succ k ih =>
    obtain ⟨h₁, h₂⟩ := Bool.and_eq_true_iff.mp h
    by_cases hm : n < lo + 2^k
    · exact ih lo hl hm h₁
    · apply ih (lo + 2^k) (by omega) _ h₂
      rw [Nat.pow_succ] at hr
      omega

-- Kernel-checked blocks of 1,024 consecutive starting values.
private theorem batch_0 : block 10 1 = true := by decide +kernel
private theorem batch_1 : block 10 1025 = true := by decide +kernel
private theorem batch_2 : block 10 2049 = true := by decide +kernel
private theorem batch_3 : block 10 3073 = true := by decide +kernel
private theorem batch_4 : block 10 4097 = true := by decide +kernel
private theorem batch_5 : block 10 5121 = true := by decide +kernel
private theorem batch_6 : block 10 6145 = true := by decide +kernel
private theorem batch_7 : block 10 7169 = true := by decide +kernel
private theorem batch_8 : block 10 8193 = true := by decide +kernel
private theorem batch_9 : block 10 9217 = true := by decide +kernel
private theorem batch_10 : block 10 10241 = true := by decide +kernel
private theorem batch_11 : block 10 11265 = true := by decide +kernel
private theorem batch_12 : block 10 12289 = true := by decide +kernel
private theorem batch_13 : block 10 13313 = true := by decide +kernel
private theorem batch_14 : block 10 14337 = true := by decide +kernel
private theorem batch_15 : block 10 15361 = true := by decide +kernel
private theorem batch_16 : block 10 16385 = true := by decide +kernel
private theorem batch_17 : block 10 17409 = true := by decide +kernel
private theorem batch_18 : block 10 18433 = true := by decide +kernel
private theorem batch_19 : block 10 19457 = true := by decide +kernel
private theorem batch_20 : block 10 20481 = true := by decide +kernel
private theorem batch_21 : block 10 21505 = true := by decide +kernel
private theorem batch_22 : block 10 22529 = true := by decide +kernel
private theorem batch_23 : block 10 23553 = true := by decide +kernel
private theorem batch_24 : block 10 24577 = true := by decide +kernel
private theorem batch_25 : block 10 25601 = true := by decide +kernel
private theorem batch_26 : block 10 26625 = true := by decide +kernel
private theorem batch_27 : block 10 27649 = true := by decide +kernel
private theorem batch_28 : block 10 28673 = true := by decide +kernel
private theorem batch_29 : block 10 29697 = true := by decide +kernel
private theorem batch_30 : block 10 30721 = true := by decide +kernel
private theorem batch_31 : block 10 31745 = true := by decide +kernel
private theorem batch_32 : block 10 32769 = true := by decide +kernel
private theorem batch_33 : block 10 33793 = true := by decide +kernel
private theorem batch_34 : block 10 34817 = true := by decide +kernel
private theorem batch_35 : block 10 35841 = true := by decide +kernel
private theorem batch_36 : block 10 36865 = true := by decide +kernel
private theorem batch_37 : block 10 37889 = true := by decide +kernel
private theorem batch_38 : block 10 38913 = true := by decide +kernel
private theorem batch_39 : block 10 39937 = true := by decide +kernel
private theorem batch_40 : block 10 40961 = true := by decide +kernel
private theorem batch_41 : block 10 41985 = true := by decide +kernel
private theorem batch_42 : block 10 43009 = true := by decide +kernel
private theorem batch_43 : block 10 44033 = true := by decide +kernel
private theorem batch_44 : block 10 45057 = true := by decide +kernel
private theorem batch_45 : block 10 46081 = true := by decide +kernel
private theorem batch_46 : block 10 47105 = true := by decide +kernel
private theorem batch_47 : block 10 48129 = true := by decide +kernel
private theorem batch_48 : block 10 49153 = true := by decide +kernel
private theorem batch_49 : block 10 50177 = true := by decide +kernel
private theorem batch_50 : block 10 51201 = true := by decide +kernel
private theorem batch_51 : block 10 52225 = true := by decide +kernel
private theorem batch_52 : block 10 53249 = true := by decide +kernel
private theorem batch_53 : block 10 54273 = true := by decide +kernel
private theorem batch_54 : block 10 55297 = true := by decide +kernel
private theorem batch_55 : block 10 56321 = true := by decide +kernel
private theorem batch_56 : block 10 57345 = true := by decide +kernel
private theorem batch_57 : block 10 58369 = true := by decide +kernel
private theorem batch_58 : block 10 59393 = true := by decide +kernel
private theorem batch_59 : block 10 60417 = true := by decide +kernel
private theorem batch_60 : block 10 61441 = true := by decide +kernel
private theorem batch_61 : block 10 62465 = true := by decide +kernel
private theorem batch_62 : block 10 63489 = true := by decide +kernel
private theorem batch_63 : block 10 64513 = true := by decide +kernel
private theorem batch_64 : block 10 65537 = true := by decide +kernel
private theorem batch_65 : block 10 66561 = true := by decide +kernel
private theorem batch_66 : block 10 67585 = true := by decide +kernel
private theorem batch_67 : block 10 68609 = true := by decide +kernel
private theorem batch_68 : block 10 69633 = true := by decide +kernel
private theorem batch_69 : block 10 70657 = true := by decide +kernel
private theorem batch_70 : block 10 71681 = true := by decide +kernel
private theorem batch_71 : block 10 72705 = true := by decide +kernel
private theorem batch_72 : block 10 73729 = true := by decide +kernel
private theorem batch_73 : block 10 74753 = true := by decide +kernel
private theorem batch_74 : block 10 75777 = true := by decide +kernel
private theorem batch_75 : block 10 76801 = true := by decide +kernel
private theorem batch_76 : block 10 77825 = true := by decide +kernel
private theorem batch_77 : block 10 78849 = true := by decide +kernel
private theorem batch_78 : block 10 79873 = true := by decide +kernel
private theorem batch_79 : block 10 80897 = true := by decide +kernel
private theorem batch_80 : block 10 81921 = true := by decide +kernel
private theorem batch_81 : block 10 82945 = true := by decide +kernel
private theorem batch_82 : block 10 83969 = true := by decide +kernel
private theorem batch_83 : block 10 84993 = true := by decide +kernel
private theorem batch_84 : block 10 86017 = true := by decide +kernel
private theorem batch_85 : block 10 87041 = true := by decide +kernel
private theorem batch_86 : block 10 88065 = true := by decide +kernel
private theorem batch_87 : block 10 89089 = true := by decide +kernel
private theorem batch_88 : block 10 90113 = true := by decide +kernel
private theorem batch_89 : block 10 91137 = true := by decide +kernel
private theorem batch_90 : block 10 92161 = true := by decide +kernel
private theorem batch_91 : block 10 93185 = true := by decide +kernel
private theorem batch_92 : block 10 94209 = true := by decide +kernel
private theorem batch_93 : block 10 95233 = true := by decide +kernel
private theorem batch_94 : block 10 96257 = true := by decide +kernel
private theorem batch_95 : block 10 97281 = true := by decide +kernel
private theorem batch_96 : block 10 98305 = true := by decide +kernel
private theorem batch_97 : block 10 99329 = true := by decide +kernel
private theorem batch_98 : block 10 100353 = true := by decide +kernel
private theorem batch_99 : block 10 101377 = true := by decide +kernel
private theorem batch_100 : block 10 102401 = true := by decide +kernel
private theorem batch_101 : block 10 103425 = true := by decide +kernel
private theorem batch_102 : block 10 104449 = true := by decide +kernel
private theorem batch_103 : block 10 105473 = true := by decide +kernel
private theorem batch_104 : block 10 106497 = true := by decide +kernel
private theorem batch_105 : block 10 107521 = true := by decide +kernel
private theorem batch_106 : block 10 108545 = true := by decide +kernel
private theorem batch_107 : block 10 109569 = true := by decide +kernel
private theorem batch_108 : block 10 110593 = true := by decide +kernel
private theorem batch_109 : block 10 111617 = true := by decide +kernel
private theorem batch_110 : block 10 112641 = true := by decide +kernel
private theorem batch_111 : block 10 113665 = true := by decide +kernel
private theorem batch_112 : block 10 114689 = true := by decide +kernel
private theorem batch_113 : block 10 115713 = true := by decide +kernel
private theorem batch_114 : block 10 116737 = true := by decide +kernel
private theorem batch_115 : block 10 117761 = true := by decide +kernel
private theorem batch_116 : block 10 118785 = true := by decide +kernel
private theorem batch_117 : block 10 119809 = true := by decide +kernel
private theorem batch_118 : block 10 120833 = true := by decide +kernel
private theorem batch_119 : block 10 121857 = true := by decide +kernel
private theorem batch_120 : block 10 122881 = true := by decide +kernel
private theorem batch_121 : block 10 123905 = true := by decide +kernel
private theorem batch_122 : block 10 124929 = true := by decide +kernel
private theorem batch_123 : block 10 125953 = true := by decide +kernel
private theorem batch_124 : block 10 126977 = true := by decide +kernel
private theorem batch_125 : block 10 128001 = true := by decide +kernel
private theorem batch_126 : block 10 129025 = true := by decide +kernel
private theorem batch_127 : block 10 130049 = true := by decide +kernel
private theorem joined_10_0 : block 11 1 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_0, batch_1⟩
private theorem joined_10_1 : block 11 2049 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_2, batch_3⟩
private theorem joined_10_2 : block 11 4097 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_4, batch_5⟩
private theorem joined_10_3 : block 11 6145 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_6, batch_7⟩
private theorem joined_10_4 : block 11 8193 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_8, batch_9⟩
private theorem joined_10_5 : block 11 10241 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_10, batch_11⟩
private theorem joined_10_6 : block 11 12289 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_12, batch_13⟩
private theorem joined_10_7 : block 11 14337 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_14, batch_15⟩
private theorem joined_10_8 : block 11 16385 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_16, batch_17⟩
private theorem joined_10_9 : block 11 18433 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_18, batch_19⟩
private theorem joined_10_10 : block 11 20481 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_20, batch_21⟩
private theorem joined_10_11 : block 11 22529 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_22, batch_23⟩
private theorem joined_10_12 : block 11 24577 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_24, batch_25⟩
private theorem joined_10_13 : block 11 26625 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_26, batch_27⟩
private theorem joined_10_14 : block 11 28673 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_28, batch_29⟩
private theorem joined_10_15 : block 11 30721 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_30, batch_31⟩
private theorem joined_10_16 : block 11 32769 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_32, batch_33⟩
private theorem joined_10_17 : block 11 34817 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_34, batch_35⟩
private theorem joined_10_18 : block 11 36865 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_36, batch_37⟩
private theorem joined_10_19 : block 11 38913 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_38, batch_39⟩
private theorem joined_10_20 : block 11 40961 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_40, batch_41⟩
private theorem joined_10_21 : block 11 43009 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_42, batch_43⟩
private theorem joined_10_22 : block 11 45057 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_44, batch_45⟩
private theorem joined_10_23 : block 11 47105 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_46, batch_47⟩
private theorem joined_10_24 : block 11 49153 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_48, batch_49⟩
private theorem joined_10_25 : block 11 51201 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_50, batch_51⟩
private theorem joined_10_26 : block 11 53249 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_52, batch_53⟩
private theorem joined_10_27 : block 11 55297 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_54, batch_55⟩
private theorem joined_10_28 : block 11 57345 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_56, batch_57⟩
private theorem joined_10_29 : block 11 59393 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_58, batch_59⟩
private theorem joined_10_30 : block 11 61441 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_60, batch_61⟩
private theorem joined_10_31 : block 11 63489 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_62, batch_63⟩
private theorem joined_10_32 : block 11 65537 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_64, batch_65⟩
private theorem joined_10_33 : block 11 67585 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_66, batch_67⟩
private theorem joined_10_34 : block 11 69633 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_68, batch_69⟩
private theorem joined_10_35 : block 11 71681 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_70, batch_71⟩
private theorem joined_10_36 : block 11 73729 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_72, batch_73⟩
private theorem joined_10_37 : block 11 75777 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_74, batch_75⟩
private theorem joined_10_38 : block 11 77825 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_76, batch_77⟩
private theorem joined_10_39 : block 11 79873 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_78, batch_79⟩
private theorem joined_10_40 : block 11 81921 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_80, batch_81⟩
private theorem joined_10_41 : block 11 83969 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_82, batch_83⟩
private theorem joined_10_42 : block 11 86017 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_84, batch_85⟩
private theorem joined_10_43 : block 11 88065 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_86, batch_87⟩
private theorem joined_10_44 : block 11 90113 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_88, batch_89⟩
private theorem joined_10_45 : block 11 92161 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_90, batch_91⟩
private theorem joined_10_46 : block 11 94209 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_92, batch_93⟩
private theorem joined_10_47 : block 11 96257 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_94, batch_95⟩
private theorem joined_10_48 : block 11 98305 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_96, batch_97⟩
private theorem joined_10_49 : block 11 100353 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_98, batch_99⟩
private theorem joined_10_50 : block 11 102401 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_100, batch_101⟩
private theorem joined_10_51 : block 11 104449 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_102, batch_103⟩
private theorem joined_10_52 : block 11 106497 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_104, batch_105⟩
private theorem joined_10_53 : block 11 108545 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_106, batch_107⟩
private theorem joined_10_54 : block 11 110593 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_108, batch_109⟩
private theorem joined_10_55 : block 11 112641 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_110, batch_111⟩
private theorem joined_10_56 : block 11 114689 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_112, batch_113⟩
private theorem joined_10_57 : block 11 116737 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_114, batch_115⟩
private theorem joined_10_58 : block 11 118785 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_116, batch_117⟩
private theorem joined_10_59 : block 11 120833 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_118, batch_119⟩
private theorem joined_10_60 : block 11 122881 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_120, batch_121⟩
private theorem joined_10_61 : block 11 124929 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_122, batch_123⟩
private theorem joined_10_62 : block 11 126977 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_124, batch_125⟩
private theorem joined_10_63 : block 11 129025 = true :=
  Bool.and_eq_true_iff.mpr ⟨batch_126, batch_127⟩
private theorem joined_11_0 : block 12 1 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_0, joined_10_1⟩
private theorem joined_11_1 : block 12 4097 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_2, joined_10_3⟩
private theorem joined_11_2 : block 12 8193 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_4, joined_10_5⟩
private theorem joined_11_3 : block 12 12289 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_6, joined_10_7⟩
private theorem joined_11_4 : block 12 16385 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_8, joined_10_9⟩
private theorem joined_11_5 : block 12 20481 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_10, joined_10_11⟩
private theorem joined_11_6 : block 12 24577 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_12, joined_10_13⟩
private theorem joined_11_7 : block 12 28673 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_14, joined_10_15⟩
private theorem joined_11_8 : block 12 32769 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_16, joined_10_17⟩
private theorem joined_11_9 : block 12 36865 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_18, joined_10_19⟩
private theorem joined_11_10 : block 12 40961 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_20, joined_10_21⟩
private theorem joined_11_11 : block 12 45057 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_22, joined_10_23⟩
private theorem joined_11_12 : block 12 49153 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_24, joined_10_25⟩
private theorem joined_11_13 : block 12 53249 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_26, joined_10_27⟩
private theorem joined_11_14 : block 12 57345 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_28, joined_10_29⟩
private theorem joined_11_15 : block 12 61441 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_30, joined_10_31⟩
private theorem joined_11_16 : block 12 65537 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_32, joined_10_33⟩
private theorem joined_11_17 : block 12 69633 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_34, joined_10_35⟩
private theorem joined_11_18 : block 12 73729 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_36, joined_10_37⟩
private theorem joined_11_19 : block 12 77825 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_38, joined_10_39⟩
private theorem joined_11_20 : block 12 81921 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_40, joined_10_41⟩
private theorem joined_11_21 : block 12 86017 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_42, joined_10_43⟩
private theorem joined_11_22 : block 12 90113 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_44, joined_10_45⟩
private theorem joined_11_23 : block 12 94209 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_46, joined_10_47⟩
private theorem joined_11_24 : block 12 98305 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_48, joined_10_49⟩
private theorem joined_11_25 : block 12 102401 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_50, joined_10_51⟩
private theorem joined_11_26 : block 12 106497 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_52, joined_10_53⟩
private theorem joined_11_27 : block 12 110593 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_54, joined_10_55⟩
private theorem joined_11_28 : block 12 114689 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_56, joined_10_57⟩
private theorem joined_11_29 : block 12 118785 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_58, joined_10_59⟩
private theorem joined_11_30 : block 12 122881 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_60, joined_10_61⟩
private theorem joined_11_31 : block 12 126977 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_10_62, joined_10_63⟩
private theorem joined_12_0 : block 13 1 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_11_0, joined_11_1⟩
private theorem joined_12_1 : block 13 8193 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_11_2, joined_11_3⟩
private theorem joined_12_2 : block 13 16385 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_11_4, joined_11_5⟩
private theorem joined_12_3 : block 13 24577 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_11_6, joined_11_7⟩
private theorem joined_12_4 : block 13 32769 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_11_8, joined_11_9⟩
private theorem joined_12_5 : block 13 40961 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_11_10, joined_11_11⟩
private theorem joined_12_6 : block 13 49153 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_11_12, joined_11_13⟩
private theorem joined_12_7 : block 13 57345 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_11_14, joined_11_15⟩
private theorem joined_12_8 : block 13 65537 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_11_16, joined_11_17⟩
private theorem joined_12_9 : block 13 73729 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_11_18, joined_11_19⟩
private theorem joined_12_10 : block 13 81921 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_11_20, joined_11_21⟩
private theorem joined_12_11 : block 13 90113 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_11_22, joined_11_23⟩
private theorem joined_12_12 : block 13 98305 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_11_24, joined_11_25⟩
private theorem joined_12_13 : block 13 106497 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_11_26, joined_11_27⟩
private theorem joined_12_14 : block 13 114689 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_11_28, joined_11_29⟩
private theorem joined_12_15 : block 13 122881 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_11_30, joined_11_31⟩
private theorem joined_13_0 : block 14 1 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_12_0, joined_12_1⟩
private theorem joined_13_1 : block 14 16385 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_12_2, joined_12_3⟩
private theorem joined_13_2 : block 14 32769 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_12_4, joined_12_5⟩
private theorem joined_13_3 : block 14 49153 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_12_6, joined_12_7⟩
private theorem joined_13_4 : block 14 65537 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_12_8, joined_12_9⟩
private theorem joined_13_5 : block 14 81921 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_12_10, joined_12_11⟩
private theorem joined_13_6 : block 14 98305 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_12_12, joined_12_13⟩
private theorem joined_13_7 : block 14 114689 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_12_14, joined_12_15⟩
private theorem joined_14_0 : block 15 1 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_13_0, joined_13_1⟩
private theorem joined_14_1 : block 15 32769 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_13_2, joined_13_3⟩
private theorem joined_14_2 : block 15 65537 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_13_4, joined_13_5⟩
private theorem joined_14_3 : block 15 98305 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_13_6, joined_13_7⟩
private theorem joined_15_0 : block 16 1 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_14_0, joined_14_1⟩
private theorem joined_15_1 : block 16 65537 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_14_2, joined_14_3⟩
private theorem joined_16_0 : block 17 1 = true :=
  Bool.and_eq_true_iff.mpr ⟨joined_15_0, joined_15_1⟩

private theorem checked : block 17 1 = true := joined_16_0

/-- Disproof of the proposition printed as R1.H1. -/
theorem no_small_pair :
    ¬ ∃ n : Nat, 0 < n ∧ n ≤ 100000 ∧ Nat.Full 3 n ∧ Nat.Full 3 (n+1) := by
  rintro ⟨n, hn, hbound, hleft, hright⟩
  have hex := block_sound 17 1 n hn (by omega) checked
  simp [excluded, Nat.not_lt.mpr hbound, List.any_eq_true] at hex
  obtain ⟨p, hmem, hp⟩ := hex
  have hprime : p.Prime := trialPrime_sound p (List.all_eq_true.mp primes_ok p hmem)
  simp [badFactor_false hn hleft hprime, badFactor_false (Nat.succ_pos n) hright hprime] at hp

/-- A witness for the cubefull variant also witnesses the main existential statement. -/
theorem witness_for_main (h : ∃ n > 0, Nat.Full 3 n ∧ Nat.Full 3 (n+1)) :
    ∃ n > 0, Nat.Full 2 n ∧ Nat.Full 3 (n+1) := by
  obtain ⟨n, hn, hleft, hright⟩ := h
  exact ⟨n, hn, Nat.full_of_le_full 2 n (by decide) hleft, hright⟩

end Erdos366Finite

-- This disproof targets the bounded child R1.H1 only.
theorem OMA.disproof :
    ¬ ∃ n : Nat, 0 < n ∧ n ≤ 100000 ∧ Nat.Full 3 n ∧ Nat.Full 3 (n+1) :=
  Erdos366Finite.no_small_pair

#print axioms OMA.disproof
#print axioms Erdos366Finite.witness_for_main
