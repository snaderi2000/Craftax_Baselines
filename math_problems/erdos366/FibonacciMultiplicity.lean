import FibonacciObstruction

/-!
# Cubes of primes in the Fibonacci branch of Erdős 366

Write `F_k` and `L_k` for the Fibonacci and Lucas numbers. For a prime
`p > 5`, the odd integer `H = (L_p^2 + 3)/4` lies strictly between
consecutive squares. Every prime divisor of `H` has Fibonacci rank `6*p`.
An odd exponent in `H` leads to a cube if the prime lies outside a
successful Pell index divisible by `p`.
-/

namespace Erdos366Pell

private def luc (n : ℕ) := 2*Nat.fib (n+1)-Nat.fib n

private theorem luc_sum (n : ℕ) : luc n + Nat.fib n = 2*Nat.fib (n+1) := by
  have := @Nat.fib_le_fib_succ n
  exact Nat.sub_add_cancel (by omega)

private theorem luc_cast (n : ℕ) :
    (luc n : ℤ) = 2*(Nat.fib (n+1) : ℤ)-(Nat.fib n : ℤ) := by
  have h : (luc n : ℤ) + Nat.fib n = 2*(Nat.fib (n+1) : ℤ) := by
    exact_mod_cast luc_sum n
  omega

private theorem fib_coords (i j : ℕ) :
    (Nat.fib (i+j) : ℤ) = (Nat.fib i : ℤ)*(Nat.fib (j+1)-Nat.fib j) +
      (Nat.fib (i+1) : ℤ)*Nat.fib j ∧
    (Nat.fib (i+j+1) : ℤ) = (Nat.fib i : ℤ)*Nat.fib j +
      (Nat.fib (i+1) : ℤ)*Nat.fib (j+1) := by
  constructor
  · cases j with
    | zero => simp
    | succ j =>
      rw [show i+(j+1)=i+j+1 by omega,Nat.fib_add,Nat.fib_add_two]
      push_cast
      ring
  · exact_mod_cast Nat.fib_add i j

private theorem fib_norm (n : ℕ) :
    (Nat.fib (n+1) : ℤ)^2 - (Nat.fib n : ℤ)*Nat.fib (n+1) - (Nat.fib n : ℤ)^2 =
      (-1 : ℤ)^n := by
  induction n with
  | zero => decide
  | succ n ih =>
    rw [Nat.fib_add_two,pow_succ (-1 : ℤ) n]
    push_cast
    nlinarith only [ih]

private theorem luc_triple {p : ℕ} (ho : Odd p) :
    luc (3*p) = luc p ^ 3 + 3*luc p := by
  have hn := fib_norm p
  rw [ho.neg_one_pow] at hn
  have hr : (luc (3*p) : ℤ) = (luc p : ℤ)^3 -
      3*(luc p : ℤ)*((Nat.fib (p+1) : ℤ)^2 -
        (Nat.fib p : ℤ)*Nat.fib (p+1) - (Nat.fib p : ℤ)^2) := by
    rw [show 3*p=p+p+p by omega,luc_cast,luc_cast,
      (fib_coords (p+p) p).1,(fib_coords (p+p) p).2,(fib_coords p p).1,(fib_coords p p).2]
    ring
  rw [hn] at hr
  exact_mod_cast (show (luc (3*p) : ℤ) = (luc p : ℤ)^3 + 3*(luc p : ℤ) by linarith [hr])

private def lucFactor (p : ℕ) := (luc p/2)*(luc p/2+1)+1

private theorem fib_dvd_gcd {q i j : ℕ} (hi : q ∣ Nat.fib i) (hj : q ∣ Nat.fib j) :
    q ∣ Nat.fib (Nat.gcd i j) := Nat.fib_gcd i j ▸ Nat.dvd_gcd hi hj

private theorem luc_facts {p : ℕ} (hp : p.Prime) (h5 : 5<p) :
    luc p = 2*(luc p/2)+1 ∧ 0<luc p/2 ∧ ¬3 ∣ luc p := by
  have h2p := ((Nat.coprime_primes Nat.prime_two hp).mpr (by omega)).gcd_eq_one
  have h3p := ((Nat.coprime_primes Nat.prime_three hp).mpr (by omega)).gcd_eq_one
  have hodd : ¬2 ∣ Nat.fib p := by
    intro hh
    have h := fib_dvd_gcd (show 2 ∣ Nat.fib 3 by decide) hh
    rw [h3p] at h
    exact (by decide : ¬2 ∣ Nat.fib 1) h
  have h3 : ¬3 ∣ luc p := by
    intro hh
    have hh' := hh.trans (dvd_mul_left (luc p) (Nat.fib p))
    change 3 ∣ Nat.fib p * (2*Nat.fib (p+1)-Nat.fib p) at hh'
    rw [←Nat.fib_two_mul] at hh'
    have h := fib_dvd_gcd (show 3 ∣ Nat.fib (2*2) by decide) hh'
    rw [Nat.gcd_mul_left,h2p] at h
    exact (by decide : ¬3 ∣ Nat.fib (2*1)) h
  have hs := luc_sum p
  have hb := Nat.le_fib_self (show 5≤p by omega)
  have hg := @Nat.fib_le_fib_succ p
  exact ⟨by omega,by omega,h3⟩

private theorem factor_identity {p : ℕ} (hp : p.Prime) (h5 : 5<p) :
    4*lucFactor p = luc p ^ 2+3 ∧ luc (3*p) = 4*luc p*lucFactor p ∧
    Nat.fib (6*p) = (4*Nat.fib (3*p)*luc p)*lucFactor p := by
  have hodd := (luc_facts hp h5).1
  have h4 : 4*lucFactor p = luc p^2+3 := by
    unfold lucFactor
    rw [hodd] at ⊢
    rw [show (2*(luc p/2)+1)/2=luc p/2 by omega]
    ring
  have h3 := luc_triple (hp.odd_of_ne_two (by omega))
  have hl : luc (3*p) = 4*luc p*lucFactor p := by
    calc
      _ = (luc p^2+3)*luc p := by rw [h3]; ring
      _ = _ := by rw [←h4]; ring
  refine ⟨h4,hl,?_⟩
  rw [show 6*p=2*(3*p) by omega,Nat.fib_two_mul]
  change Nat.fib (3*p)*luc (3*p)=_
  rw [hl]
  ring

private theorem lucFactor_odd (p : ℕ) : ¬2 ∣ lucFactor p := by
  let j := luc p/2
  change ¬2 ∣ j*(j+1)+1
  have hj : 2 ∣ j*(j+1) := by
    rcases Nat.even_or_odd j with ⟨k,hk⟩ | ⟨k,hk⟩
    · exact dvd_mul_of_dvd_left ⟨k,by omega⟩ _
    · exact dvd_mul_of_dvd_right ⟨k+1,by omega⟩ _
  omega

private theorem lucFactor_nonsquare {p : ℕ} (hp : p.Prime) (h5 : 5<p) :
    ¬ IsSquare (lucFactor p) := by
  let j := luc p/2
  have hj : 0<j := (luc_facts hp h5).2.1
  rintro ⟨t,ht⟩
  change j*(j+1)+1=t*t at ht
  by_cases h : t≤j
  · have hh := Nat.mul_self_le_mul_self h
    nlinarith
  · have hh := Nat.mul_self_le_mul_self (show j+1≤t by omega)
    nlinarith

private theorem odd_divisor_of_nonsquare {a : ℕ} (ha : a≠0) (hns : ¬ IsSquare a) :
    ∃ q, q.Prime ∧ q ∣ a ∧ (q^2 ∣ a → q^3 ∣ a) := by
  classical
  by_contra! h
  have htwo (q : ℕ) (hq : q∈a.primeFactors) : a.factorization q=2 := by
    obtain ⟨hp,hd,_⟩ := Nat.mem_primeFactors.mp hq
    obtain ⟨h2,h3⟩ := h q hp hd
    rw [hp.pow_dvd_iff_le_factorization ha] at h2 h3
    omega
  apply hns
  refine ⟨∏ q∈a.primeFactors,q,?_⟩
  calc
    a = ∏ q∈a.primeFactors,q^a.factorization q := Nat.prod_primeFactors_pow_factorization ha
    _ = ∏ q∈a.primeFactors,q*q := Finset.prod_congr rfl (fun q hq => by rw [htwo q hq,pow_two])
    _ = _ := Finset.prod_mul_distrib

/-- The positive indices where `q` divides a Fibonacci number are exactly
the multiples of `d`; the equivalence also holds at zero. -/
def HasFibRank (q d : ℕ) := ∀ k : ℕ, q ∣ Nat.fib k ↔ d ∣ k

private theorem factor_disjoint {p q : ℕ} (hp : p.Prime) (h5 : 5<p)
    (hq : q.Prime) (hd : q ∣ lucFactor p) :
    ¬q ∣ 4 ∧ ¬q ∣ Nat.fib (3*p) ∧ ¬q ∣ luc p := by
  obtain ⟨h4,hl,_⟩ := factor_identity hp h5
  have hn2 : ¬q ∣ 2 := by
    intro h
    have he := (Nat.dvd_prime Nat.prime_two).mp h
    rcases he with h | h
    · exact hq.ne_one h
    · exact lucFactor_odd p (h ▸ hd)
  have hl3 : q ∣ luc (3*p) := hl ▸ dvd_mul_of_dvd_right hd _
  have hnf : ¬q ∣ Nat.fib (3*p) := by
    intro h
    have hs := (dvd_add hl3 h)
    rw [luc_sum] at hs
    have hnext := (hq.dvd_mul.mp hs).resolve_left hn2
    have hg := Nat.dvd_gcd h hnext
    rw [(Nat.fib_coprime_fib_succ (3*p)).gcd_eq_one] at hg
    exact hq.not_dvd_one hg
  refine ⟨fun h => hn2 ((hq.dvd_mul.mp (show q ∣ 2*2 from h)).elim id id),hnf,?_⟩
  intro h
  have hboth : q ∣ luc p^2+3 := h4 ▸ dvd_mul_of_dvd_right hd 4
  have h3 := (Nat.dvd_add_iff_right (h.trans (dvd_pow_self _ (by decide : 2≠0)))).mpr hboth
  rcases (Nat.dvd_prime Nat.prime_three).mp h3 with hh | hh
  · exact hq.ne_one hh
  · exact (luc_facts hp h5).2.2 (hh ▸ h)

private theorem factor_rank {p q : ℕ} (hp : p.Prime) (h5 : 5<p)
    (hq : q.Prime) (hd : q ∣ lucFactor p) : HasFibRank q (6*p) := by
  obtain ⟨h4,h3p,hl⟩ := factor_disjoint hp h5 hq hd
  have h6p : q ∣ Nat.fib (6*p) := (factor_identity hp h5).2.2 ▸ dvd_mul_of_dvd_right hd _
  have h2p : ¬q ∣ Nat.fib (2*p) := by
    rw [Nat.fib_two_mul]
    intro h
    rcases hq.dvd_mul.mp h with h | h
    · exact h3p (h.trans (Nat.fib_dvd _ _ (Nat.dvd_mul_left p 3)))
    · exact hl h
  have h6 : ¬q ∣ Nat.fib 6 := by
    intro h
    change q ∣ 2*4 at h
    rcases hq.dvd_mul.mp h with h | h
    · exact h4 (h.trans (by decide : 2 ∣ 4))
    · exact h4 h
  intro k
  refine ⟨?_,fun h => h6p.trans (Nat.fib_dvd _ _ h)⟩
  intro hk
  let g := Nat.gcd (6*p) k
  have hgq : q ∣ Nat.fib g := fib_dvd_gcd h6p hk
  obtain ⟨t,ht⟩ := Nat.gcd_dvd_left (6*p) k
  change 6*p=g*t at ht
  by_contra hbad
  have ht1 : t≠1 := by
    intro h
    rw [h,mul_one] at ht
    exact hbad (ht ▸ Nat.gcd_dvd_right (6*p) k)
  obtain ⟨l,hlp,s,hs⟩ := Nat.exists_prime_and_dvd ht1
  rw [hs] at ht
  have hld : l ∣ 6*p := ⟨g*s,by rw [ht]; ring⟩
  rcases hlp.dvd_mul.mp hld with hl6 | hlp'
  · rcases hlp.dvd_mul.mp (show l ∣ 2*3 from hl6) with h2 | h3
    · have he := ((Nat.dvd_prime Nat.prime_two).mp h2).resolve_left hlp.ne_one
      subst l
      exact h3p (hgq.trans (Nat.fib_dvd _ _ ⟨s,by linarith only [ht]⟩))
    · have he := ((Nat.dvd_prime Nat.prime_three).mp h3).resolve_left hlp.ne_one
      subst l
      exact h2p (hgq.trans (Nat.fib_dvd _ _ ⟨s,by linarith only [ht]⟩))
  · have he := ((Nat.dvd_prime hp).mp hlp').resolve_left hlp.ne_one
    subst l
    have hh : p*6=p*(g*s) := by rw [mul_comm p 6,ht]; ring
    exact h6 (hgq.trans (Nat.fib_dvd _ _ ⟨s,Nat.eq_of_mul_eq_mul_left hp.pos hh⟩))

private theorem factor_prime_gt_five {q p : ℕ} (h5 : 5<p)
    (hq : q.Prime) (hr : HasFibRank q (6*p)) : 5<q := by
  have small (k : ℕ) (hk : 0<k) (hk' : k<6*p) : ¬q ∣ Nat.fib k := fun h =>
    (not_le_of_gt hk') (Nat.le_of_dvd hk ((hr k).mp h))
  by_contra! hq5
  interval_cases q
  · exact (by decide : ¬Nat.Prime 0) hq
  · exact (by decide : ¬Nat.Prime 1) hq
  · exact small 3 (by decide) (by omega) (by decide)
  · exact small 4 (by decide) (by omega) (by decide)
  · exact (by decide : ¬Nat.Prime 4) hq
  · exact small 5 (by decide) (by omega) (by decide)

/-- At least one positive Fibonacci number is divisible by this prime, and its
cube divides every Fibonacci number divisible by the prime. -/
def FibCubePrime (q : ℕ) := q.Prime ∧ (∃ d>0, q ∣ Nat.fib d) ∧
  ∀ k : ℕ, q ∣ Nat.fib k → q^3 ∣ Nat.fib k

/-- Each prime divisor p>5 of a successful index forces a prime of rank 6p.
If that prime does not divide the index, its cube occurs at its first
Fibonacci occurrence and hence at every occurrence. -/
theorem cube_prime_or_index_divisor {m p : ℕ} (hf : Nat.Full 3 (pellProduct 5 (9,2) m))
    (hp : p.Prime) (h5 : 5<p) (hpm : p ∣ m) :
    ∃ q>5, q.Prime ∧ HasFibRank q (6*p) ∧ (¬q ∣ m → FibCubePrime q) := by
  obtain ⟨q,hq,hd,hmult⟩ := odd_divisor_of_nonsquare (by unfold lucFactor; omega)
    (lucFactor_nonsquare hp h5)
  have hr := factor_rank hp h5 hq hd
  have hq5 := factor_prime_gt_five h5 hq hr
  have hterm := (hr (6*p)).mpr (dvd_refl _)
  refine ⟨q,hq5,hq,hr,?_⟩
  intro hqm
  have hq6 : ¬q ∣ 6 := by
    intro h
    have hh := Nat.le_of_dvd (by decide : 0<6) h
    have he : q=6 := by omega
    exact (by decide : ¬Nat.Prime 6) (he ▸ hq)
  have hs := fib_rank_square_of_full hf hq hq5 (by omega : 0<6*p) (Nat.mul_dvd_mul_left 6 hpm)
    hterm (fun h => (hq.dvd_mul.mp h).elim hq6 hqm)
  have hfactors := (factor_identity hp h5).2.2
  rw [hfactors] at hs
  obtain ⟨h4,hF,hL⟩ := factor_disjoint hp h5 hq hd
  have hcop : ¬q ∣ 4*Nat.fib (3*p)*luc p := fun h =>
    (hq.dvd_mul.mp h).elim (fun j => (hq.dvd_mul.mp j).elim h4 hF) hL
  have hcube := hmult (((hq.coprime_iff_not_dvd.mpr hcop).pow_left 2).dvd_of_dvd_mul_left hs)
  have hc : q^3 ∣ Nat.fib (6*p) := hfactors ▸ dvd_mul_of_dvd_right hcube _
  exact ⟨hq,⟨6*p,by omega,hterm⟩,fun k hk => hc.trans (Nat.fib_dvd _ _ ((hr k).mp hk))⟩

private theorem rank_unique {q d e : ℕ} (hd : HasFibRank q d) (he : HasFibRank q e) : d=e :=
  Nat.dvd_antisymm ((hd e).mp ((he e).mpr (dvd_refl e)))
    ((he d).mp ((hd d).mpr (dvd_refl d)))

private def testParent (q e p : ℕ) : Bool :=
  if 5<p ∧ p ∣ e/6 then
    if p.Prime then decide (¬q ∣ fibonacciResidue q (6*p)) else true
  else true

private def validRoot (v : ℕ × ℕ) : Bool :=
  let (q,e) := v
  decide (q∈fiveForcedPrimes ∧ 5<q ∧ 0<e ∧ q ∣ fibonacciResidue q e) &&
    (if 6 ∣ e then (List.range (e/6+1)).all (testParent q e) else true)

private theorem validRoot_sound {q e : ℕ} (h : validRoot (q,e)=true) :
    q∈fiveForcedPrimes ∧ 5<q ∧ ∀ p>5, p.Prime → ¬HasFibRank q (6*p) := by
  simp only [validRoot,Bool.and_eq_true,decide_eq_true_eq] at h
  obtain ⟨⟨hmem,hq5,hepos,hdiv⟩,hcheck⟩ := h
  refine ⟨hmem,hq5,?_⟩
  intro p h5 hp hr
  have hde := (hr e).mp (((fibonacciResidue_correct q e).dvd_iff (dvd_refl q)).mp hdiv)
  have h6 : 6 ∣ e := (Nat.dvd_mul_right 6 p).trans hde
  change (if 6 ∣ e then (List.range (e/6+1)).all (testParent q e) else true)=true at hcheck
  rw [if_pos h6] at hcheck
  obtain ⟨t,ht⟩ := hde
  have hquot : e/6=p*t := by rw [ht,Nat.mul_assoc]; simp
  have hpd : p ∣ e/6 := ⟨t,hquot⟩
  have hle := Nat.le_of_dvd (show 0<e/6 by omega) hpd
  have hb := List.all_eq_true.mp hcheck p (List.mem_range.mpr (by omega))
  simp only [testParent,if_pos (And.intro h5 hpd),if_pos hp,decide_eq_true_eq] at hb
  exact hb (((fibonacciResidue_correct q (6*p)).dvd_iff (dvd_refl q)).mpr
    ((hr (6*p)).mpr (dvd_refl _)))

-- A pair (q,e) supplies a positive index e with q dividing F_e.
-- If 6 divides e, the checker also excludes every possible prime parent.
private def rootData : List (ℕ × ℕ) :=
  [(11,10), (31,30), (41,20), (43,44), (61,15), (89,11), (163,164),
   (179,178), (199,22), (257,129), (307,44), (311,310), (331,110), (359,358),
   (397,199), (431,430), (557,31), (613,307), (661,55), (719,718), (821,205),
   (977,163), (1069,89), (1097,183), (1193,597), (1229,614), (1231,410), (1291,430),
   (1321,660), (1439,1438), (1721,430), (1723,1724), (1831,1830), (1861,930), (2137,1069),
   (2153,1077), (2389,398), (2417,31), (2441,305), (2459,2458), (2521,60), (2671,2670),
   (2683,2684), (2729,682), (2789,41), (2837,1419), (2879,2878), (3083,3084), (3449,1724),
   (3581,1790), (3677,1839), (3907,3908), (4273,2137), (4513,61), (4651,930), (4919,4918),
   (5417,129), (5519,5518), (5581,465), (5653,257), (5741,410), (6101,305), (6131,6130),
   (6221,3110), (6521,815), (6569,3284), (6709,86), (6883,6884), (6899,6898), (7297,3649),
   (7321,1830), (7369,921), (7477,3739), (7757,1293), (8513,129), (8627,8628), (8629,2157),
   (9461,2365), (9781,4890), (9791,9790), (9839,9838), (10169,5084), (10337,5169), (10691,2138),
   (10771,3590), (10859,10858), (11489,1436), (11813,537), (11941,2985), (12253,6127), (12281,3070),
   (12829,3207), (12911,2582), (12917,6459), (12923,1436), (12959,682), (13163,13164), (13241,6620),
   (13331,13330), (13417,6709), (13421,671), (13679,1954), (13799,13798), (14321,3580), (14323,14324),
   (14563,14564), (14593,7297), (14737,7369), (14747,14748), (14753,7377), (15307,15308), (15629,7814),
   (15737,7869), (15739,15738), (15817,7909), (15881,7940), (16097,2683), (16319,16318), (16421,4105),
   (16553,8277), (16741,930), (17027,5676), (17231,3446), (17257,8629), (17467,17468), (18041,9020),
   (18311,18310), (18493,1321), (18661,9330), (18911,18910), (19541,9770), (19681,615), (19763,244),
   (19801,33), (19861,1655)]

set_option maxRecDepth 20000 in
set_option maxHeartbeats 5000000 in
private theorem rootData_checked : rootData.all validRoot=true := by decide +kernel

private theorem roots_for_index {m : ℕ} (hf : Nat.Full 3 (pellProduct 5 (9,2) m)) :
    ∃ R : Finset ℕ, R.card=135 ∧ ∀ q∈R, q.Prime ∧ 5<q ∧ q ∣ m ∧
      ∀ p>5, p.Prime → ¬HasFibRank q (6*p) := by
  refine ⟨(rootData.map Prod.fst).toFinset,by decide +kernel,?_⟩
  intro q hq
  obtain ⟨⟨r,e⟩,hrow,he⟩ := List.mem_map.mp (List.mem_toFinset.mp hq)
  change r=q at he
  subst r
  have ⟨hmem,h5,hno⟩ := validRoot_sound (List.all_eq_true.mp rootData_checked (q,e) hrow)
  have ⟨hp,hd⟩ := fiveForcedPrimes_sound hf hmem
  exact ⟨hp,h5,hd,hno⟩

/-- A positive consecutive cubefull pair with product five times a square
would force at least 135 distinct primes whose cubes divide every Fibonacci
number the respective prime divides. All rank and counting inputs are proved. -/
theorem many_fib_cube_primes_of_five_pair {n z : ℕ} (hn : 0<n) (he : n*(n+1)=5*z^2)
    (hl : Nat.Full 3 n) (hr : Nat.Full 3 (n+1)) :
    ∃ Q : Finset ℕ, 135 ≤ Q.card ∧ ∀ q∈Q, 5<q ∧ FibCubePrime q := by
  classical
  obtain ⟨m,hm,_,_,hf⟩ := five_pair_index hn he hl hr
  obtain ⟨R,hcount,hR⟩ := roots_for_index hf
  let S := m.primeFactors.filter (5<·)
  have inS {p : ℕ} : p∈S ↔ p.Prime ∧ p ∣ m ∧ 5<p := by
    simp only [S,Finset.mem_filter,Nat.mem_primeFactors,hm.ne',ne_eq,not_false_eq_true,and_true]
    tauto
  have hchoose (p : ↥S) := cube_prime_or_index_divisor hf (inS.mp p.property).1
    (inS.mp p.property).2.2 (inS.mp p.property).2.1
  choose f h5 hprime hrank hcube using hchoose
  have hinj : Function.Injective f := by
    intro p s heq
    have h := hrank p
    rw [heq] at h
    have hps := rank_unique h (hrank s)
    exact Subtype.ext (Nat.eq_of_mul_eq_mul_left (by decide : 0<6) hps)
  let T := S.attach.image f
  have hsize : T.card=S.card := by simp [T,Finset.card_image_of_injective _ hinj]
  have hRT : R ⊆ S \ T := by
    intro q hq
    obtain ⟨hp,hq5,hd,hno⟩ := hR q hq
    refine Finset.mem_sdiff.mpr ⟨inS.mpr ⟨hp,hd,hq5⟩,?_⟩
    intro ht
    obtain ⟨p,_,h⟩ := Finset.mem_image.mp ht
    subst q
    exact hno p.val (inS.mp p.property).2.2 (inS.mp p.property).1 (hrank p)
  refine ⟨T \ S,?_,?_⟩
  · have hc := Finset.card_le_card hRT
    rw [Finset.card_sdiff] at hc ⊢
    rw [Finset.inter_comm] at hc
    omega
  · intro q hq
    obtain ⟨ht,hout⟩ := Finset.mem_sdiff.mp hq
    obtain ⟨p,_,h⟩ := Finset.mem_image.mp ht
    subst q
    exact ⟨h5 p,hcube p (fun h => hout (inS.mpr ⟨hprime p,h,h5 p⟩))⟩

/-- A forced doubling can introduce a single new prime to exponent six. -/
theorem doubling_with_repeated_new_prime :
    pellProduct 182 (27,1) 1 = 2*7*13 ∧
    ¬2^3 ∣ pellProduct 182 (27,1) 1 ∧
    pellProduct 182 (27,1) 2 = (2^3*7*13)*3^6 ∧
    (pellProduct 182 (27,1) 2).primeFactors \ (pellProduct 182 (27,1) 1).primeFactors = {3} := by
  decide +kernel

end Erdos366Pell

#print axioms Erdos366Pell.cube_prime_or_index_divisor
#print axioms Erdos366Pell.many_fib_cube_primes_of_five_pair
#print axioms Erdos366Pell.doubling_with_repeated_new_prime
