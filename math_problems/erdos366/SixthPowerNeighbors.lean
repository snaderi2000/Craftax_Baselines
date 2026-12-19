import ThreePowerNeighbors
import Mathlib.Data.Nat.Factorization.Basic

/-!
# Cubefull integers one above a sixth power

The factors of `x^6+1` are coprime and carry primes of orders four and twelve.
This lets one read off restrictions on the two prime factorizations separately.

There is a further consequence of `few_primes_force_power` in ordinary
number theory. For x ≥ 2, Catalan's theorem excludes a perfect power x²+1,
since the lower member of the exceptional pair 8, 9 is not a square. Set
t=x²−1 in the other factor, which is t²+t+1. The Nagell–Ljunggren result
for this quadratic gives only t=18 among positive t. This would give x²=19.
Thus a cubefull x⁶+1 must have at least four distinct prime divisors.
The two classical classifications are used in this paragraph.

References: P. Mihăilescu, J. reine angew. Math. 572 (2004), 167–195,
doi:10.1515/crll.2004.048. For the quadratic classification see Lemma 2 in
N. Terai and K. Takakuwa, International Mathematical Forum 8 (2013), 957–965.
-/

namespace Erdos366Sixth

def phiFour (x : ℕ) := x^2 + 1

def phiTwelve (x : ℕ) := x^2 * (x^2-1) + 1

private theorem twelve_identity {x : ℕ} (hx : 0<x) :
    phiTwelve x + x^2 = x^4+1 := by
  have h := Nat.sub_add_cancel (show 1≤x^2 from pow_pos hx 2)
  unfold phiTwelve
  nlinarith only [congrArg (fun z : ℕ => x^2*z) h]

theorem sixth_factorization {x : ℕ} (hx : 0<x) :
    x^6+1 = phiFour x * phiTwelve x := by
  have h := twelve_identity hx
  unfold phiFour
  nlinarith only [h, congrArg (fun z : ℕ => x^2*z) h]

private theorem square_residue_three (x : ℕ) : x^2%3=0 ∨ x^2%3=1 := by
  rw [pow_two,Nat.mul_mod]
  have h := Nat.mod_lt x (by decide : 0<3)
  interval_cases (x%3) <;> decide

theorem coprime_factors {x : ℕ} (hx : 2≤x) : (phiFour x).Coprime (phiTwelve x) := by
  have h3 : (phiFour x).Coprime 3 := Nat.prime_three.coprime_iff_not_dvd.mpr
    (show ¬3 ∣ phiFour x by have := square_residue_three x; unfold phiFour; omega) |>.symm
  have hx2 : 2≤x^2 := by nlinarith
  have he : phiTwelve x = (x^2-2)*phiFour x+3 := by
    have h := Nat.sub_add_cancel hx2
    have ht := twelve_identity (show 0<x by omega)
    unfold phiFour
    nlinarith only [h,ht,congrArg (fun z : ℕ => x^2*z) h]
  rw [he,Nat.add_comm]
  exact (Nat.coprime_add_iff_left (Nat.dvd_mul_left _ _)).mpr h3

private theorem full_left {a b : ℕ} (ha : 0<a) (hb : 0<b) (hc : a.Coprime b)
    (hf : Nat.Full 3 (a*b)) : Nat.Full 3 a := by
  intro p hm
  obtain ⟨hp,hd,_⟩ := Nat.mem_primeFactors.mp hm
  have h := hf p (Nat.mem_primeFactors.mpr
    ⟨hp,dvd_mul_of_dvd_left hd b,(Nat.mul_pos ha hb).ne'⟩)
  exact ((Nat.Coprime.of_dvd_left hd hc).pow_left 3).dvd_of_dvd_mul_left
    (by simpa [Nat.mul_comm] using h)

theorem factors_full {x : ℕ} (hx : 2≤x) (hf : Nat.Full 3 (x^6+1)) :
    Nat.Full 3 (phiFour x) ∧ Nat.Full 3 (phiTwelve x) := by
  rw [sixth_factorization (by omega : 0<x)] at hf
  have ha : 0<phiFour x := by unfold phiFour; omega
  have hb : 0<phiTwelve x := by unfold phiTwelve; omega
  exact ⟨full_left ha hb (coprime_factors hx) hf,
    full_left hb ha (coprime_factors hx).symm (by simpa [Nat.mul_comm] using hf)⟩

private theorem power_of_one_prime {n : ℕ} (hn : 1<n) (hf : Nat.Full 3 n)
    (hcard : n.primeFactors.card≤1) : ∃ p e : ℕ, p.Prime ∧ 3≤e ∧ n=p^e := by
  obtain ⟨p,hp,hpd⟩ := Nat.exists_prime_and_dvd (by omega : n≠1)
  have hmem : p∈n.primeFactors := Nat.mem_primeFactors.mpr ⟨hp,hpd,by omega⟩
  have hcard' : n.primeFactors.card=1 := by
    have := Finset.card_pos.mpr (show n.primeFactors.Nonempty from ⟨p,hmem⟩)
    omega
  obtain ⟨q,hq⟩ := Finset.card_eq_one.mp hcard'
  have heq : p=q := by simpa [hq] using hmem
  subst q
  have fac := Nat.prod_primeFactors_pow_factorization (by omega : n≠0)
  rw [hq,Finset.prod_singleton] at fac
  exact ⟨p,n.factorization p,hp,(hp.pow_dvd_iff_le_factorization (by omega)).mp (hf p hmem),fac⟩

/-- With at most three primes in the successor, one of the two coprime factors
would be a single prime power of exponent at least three. -/
theorem few_primes_force_power {x : ℕ} (hx : 2≤x) (hf : Nat.Full 3 (x^6+1))
    (hc : (x^6+1).primeFactors.card≤3) :
    ∃ p e : ℕ, p.Prime ∧ 3≤e ∧ (phiFour x=p^e ∨ phiTwelve x=p^e) := by
  obtain ⟨hA,hB⟩ := factors_full hx hf
  have hcop := coprime_factors hx
  rw [sixth_factorization (by omega : 0<x),hcop.primeFactors_mul,
    Finset.card_union_of_disjoint hcop.disjoint_primeFactors] at hc
  by_cases h : (phiFour x).primeFactors.card≤1
  · have hgt : 1<phiFour x := by unfold phiFour; have := pow_pos (by omega : 0<x) 2; omega
    obtain ⟨p,e,hp,he,hv⟩ := power_of_one_prime hgt hA h
    exact ⟨p,e,hp,he,Or.inl hv⟩
  · have hsq : 1<x^2 := one_lt_pow₀ (by omega : 1<x) (by decide)
    have hgt : 1<phiTwelve x := by
      unfold phiTwelve
      have := Nat.mul_pos (by omega : 0<x^2) (by omega : 0<x^2-1)
      omega
    obtain ⟨p,e,hp,he,hv⟩ := power_of_one_prime hgt hB (by omega)
    exact ⟨p,e,hp,he,Or.inr hv⟩

private theorem even_base {x : ℕ} (hf : Nat.Full 3 (x^6+1)) : Even x := by
  rcases Nat.even_or_odd x with he|ho
  · exact he
  · obtain ⟨t,ht⟩ := ho.pow (n:=3)
    have h6 : x^6=4*(t*(t+1))+1 := by rw [show 6=3*2 by decide,pow_mul,ht]; ring
    have hd := hf 2 (Nat.mem_primeFactors.mpr ⟨Nat.prime_two,(by omega),by omega⟩)
    change 8 ∣ x^6+1 at hd
    omega

private theorem cast_nonzero {q k : ℕ} (h : ¬q ∣ k) : (k : ZMod q)≠0 :=
  fun he => h ((ZMod.natCast_eq_zero_iff k q).mp he)

private theorem order_four {x q : ℕ} (he : Even x) (hq : q.Prime) (hd : q ∣ phiFour x) :
    orderOf (x : ZMod q) = 4 := by
  have : Fact q.Prime := ⟨hq⟩
  have hq2 : q≠2 := by
    rintro rfl
    obtain ⟨y,hy⟩ := he
    unfold phiFour at hd
    rw [hy,show (y+y)^2=4*y^2 by ring] at hd
    omega
  have h2 : (2:ZMod q)≠0 := by
    exact_mod_cast cast_nonzero (show ¬q ∣ 2 from
      fun h => hq2 ((Nat.prime_dvd_prime_iff_eq hq Nat.prime_two).mp h))
  have h := (ZMod.natCast_eq_zero_iff _ q).mpr hd
  simp only [phiFour,Nat.cast_add,Nat.cast_one,Nat.cast_pow] at h
  have hneg : (x:ZMod q)^2 = -1 := eq_neg_of_add_eq_zero_left h
  have h4 : (x:ZMod q)^4=1 := by rw [show 4=2*2 by decide,pow_mul,hneg]; norm_num
  apply orderOf_eq_of_pow_and_pow_div_prime (by decide : 0<4) h4
  intro p hp hd'
  have hpp : p=2 := (Nat.prime_dvd_prime_iff_eq hp Nat.prime_two).mp
    (hp.dvd_of_dvd_pow (show p ∣ 2^2 from hd'))
  subst p
  change (x:ZMod q)^2≠1
  intro hc
  rw [hc] at h
  exact h2 (by simpa only [one_add_one_eq_two] using h)

private theorem order_twelve {x q : ℕ} (hx : 2≤x) (hq : q.Prime) (hd : q ∣ phiTwelve x) :
    orderOf (x : ZMod q) = 12 := by
  have : Fact q.Prime := ⟨hq⟩
  have idn := twelve_identity (show 0<x by omega)
  have hq2 : q≠2 := by
    rintro rfl
    have par : x^2%2=0 ∨ x^2%2=1 := by omega
    have hp : x^4%2=x^2%2 := by
      rw [show 4=2*2 by decide,pow_mul,pow_two,Nat.mul_mod]
      rcases par with h|h <;> rw [h]
    omega
  have hq3 : q≠3 := by
    rintro rfl
    have h := square_residue_three x
    have hp : x^4%3=x^2%3 := by
      rw [show 4=2*2 by decide,pow_mul,pow_two,Nat.mul_mod]
      rcases h with h|h <;> rw [h]
    omega
  have h2 : (2:ZMod q)≠0 := by
    exact_mod_cast cast_nonzero (show ¬q ∣ 2 from
      fun h => hq2 ((Nat.prime_dvd_prime_iff_eq hq Nat.prime_two).mp h))
  have h3 : (3:ZMod q)≠0 := by
    exact_mod_cast cast_nonzero (show ¬q ∣ 3 from
      fun h => hq3 ((Nat.prime_dvd_prime_iff_eq hq Nat.prime_three).mp h))
  let t : ZMod q := x
  have hc : (phiTwelve x : ZMod q)=0 := (ZMod.natCast_eq_zero_iff _ q).mpr hd
  have hh : t^2=t^4+1 := by
    have h : (phiTwelve x : ZMod q)+t^2=t^4+1 := by
      simpa [t] using congrArg (fun z : ℕ => (z : ZMod q)) idn
    simpa [hc] using h
  have hneg : t^6 = -1 := by
    have hid : t^6+1=(t^2+1)*(t^4+1-t^2) := by ring
    rw [←hh,sub_self,mul_zero] at hid
    exact eq_neg_of_add_eq_zero_left hid
  have h12 : t^12=1 := by rw [show 12=6*2 by decide,pow_mul,hneg]; norm_num
  apply orderOf_eq_of_pow_and_pow_div_prime (by decide : 0<12) h12
  intro p hp hdiv
  have split := hp.dvd_mul.mp (show p ∣ 2^2*3 from hdiv)
  rcases split with hd2|hd3
  · have he := (Nat.prime_dvd_prime_iff_eq hp Nat.prime_two).mp (hp.dvd_of_dvd_pow hd2)
    subst p
    change t^6 ≠ 1
    intro h
    have hone : (1:ZMod q) + 1 = 0 :=
      (congrArg (·+1) (h.symm.trans hneg)).trans (neg_add_cancel _)
    exact h2 (by simpa only [one_add_one_eq_two] using hone)
  · have he := (Nat.prime_dvd_prime_iff_eq hp Nat.prime_three).mp hd3
    subst p
    change t^4 ≠ 1
    intro h
    have hsq : t^2=2 := by rw [h] at hh; simpa only [one_add_one_eq_two] using hh
    have hf : (2:ZMod q)^2=1 := by rw [←hsq,←pow_mul]; exact h
    have hv : (2:ZMod q)^2=(3:ZMod q)+1 := by norm_num
    exact h3 (add_right_cancel (show (3:ZMod q)+1=0+1 by simpa using hv.symm.trans hf))

private theorem fourth_of_non_cube {n : ℕ} (hn : 0<n) (hf : Nat.Full 3 n)
    (hnc : ∀ z : ℕ, n≠z^3) : ∃ p ∈ n.primeFactors, p^4 ∣ n := by
  by_contra! hall
  have he (p : ℕ) (hp : p∈n.primeFactors) : n.factorization p=3 := by
    have pp := Nat.prime_of_mem_primeFactors hp
    have h3 := (pp.pow_dvd_iff_le_factorization hn.ne').mp (hf p hp)
    have h4 : ¬ 4 ≤ n.factorization p := fun h =>
      hall p hp ((pp.pow_dvd_iff_le_factorization hn.ne').mpr h)
    omega
  apply hnc (∏ p ∈ n.primeFactors,p)
  calc
    n = ∏ p ∈ n.primeFactors,p^n.factorization p := Nat.prod_primeFactors_pow_factorization hn.ne'
    _ = ∏ p ∈ n.primeFactors,p^3 := Finset.prod_congr rfl (fun p hp => by rw [he p hp])
    _ = _ := by rw [Finset.prod_pow]

private theorem between_cubes {n a : ℕ} (hl : a^3<n) (hu : n<(a+1)^3) :
    ∀ z : ℕ, n≠z^3 := by
  rintro z rfl
  by_cases h : z≤a
  · exact (not_lt_of_ge (Nat.pow_le_pow_left h 3)) hl
  · exact (not_lt_of_ge (Nat.pow_le_pow_left (show a+1≤z by omega) 3)) hu

private theorem four_at_cube_not_cube {x : ℕ} (hx : 2≤x) :
    ∀ z : ℕ, phiFour (x^3)≠z^3 := by
  apply between_cubes (a:=x^2)
  · unfold phiFour
    nlinarith
  · unfold phiFour
    nlinarith [sq_pos_of_pos (show 0<x by omega)]

private theorem twelve_at_cube_not_cube {x : ℕ} (hx : 2≤x) :
    ∀ z : ℕ, phiTwelve (x^3)≠z^3 := by
  have ht := twelve_identity (show 0<x^3 by positivity)
  have h4 : 1≤x^4 := pow_pos (show 0<x by omega) 4
  obtain ⟨u,hu⟩ := Nat.exists_eq_succ_of_ne_zero (show x^4≠0 by omega)
  have h6 : (x^3)^2 ≤ (x^4)^2 := by
    rw [←pow_mul,←pow_mul]
    exact Nat.pow_le_pow_right (by omega) (by decide)
  have hid : (x^3)^4=(x^4)^3 := by ring
  rw [hid,hu] at ht
  rw [hu] at h6
  apply between_cubes (a:=u)
  · nlinarith only [ht,h6,h4,hu]
  · change phiTwelve (x^3)<u.succ^3
    have hg : 1<(x^3)^2 := one_lt_pow₀ (one_lt_pow₀ (by omega) (by decide)) (by decide)
    omega

private theorem square_minus_one {b : ℕ} (hb : 0<b) : b^2-1=(b-1)*(b+1) := by
  obtain ⟨v,hv⟩ := Nat.exists_eq_succ_of_ne_zero hb.ne'
  rw [hv]
  simp only [Nat.succ_sub_one,Nat.succ_eq_add_one]
  have h : (v+1)^2=v*(v+1+1)+1 := by ring
  omega

private theorem four_dvd {x : ℕ} (hx : 0<x) : phiFour x ∣ x^4-1 := by
  rw [show 4=2*2 by decide,pow_mul,square_minus_one (pow_pos hx 2)]
  exact dvd_mul_left _ _

private theorem twelve_dvd {x : ℕ} (hx : 0<x) : phiTwelve x ∣ x^12-1 := by
  have hd : phiTwelve x ∣ x^6+1 := sixth_factorization hx ▸ dvd_mul_left _ _
  rw [show 12=6*2 by decide,pow_mul,square_minus_one (pow_pos hx 6)]
  exact hd.trans (dvd_mul_left _ _)

private theorem fermat_power {x d p e : ℕ} (hx : 0<x) (hp : p.Prime) (hd : 0<d)
    (ho : orderOf (x:ZMod p)=d) (hv : p^e ∣ x^d-1) : p^e ∣ x^(p-1)-1 := by
  have : Fact p.Prime := ⟨hp⟩
  have hpow := pow_orderOf_eq_one (x:ZMod p)
  rw [ho] at hpow
  have hne : (x:ZMod p)≠0 := by
    intro h
    rw [h,zero_pow hd.ne'] at hpow
    exact zero_ne_one hpow
  have h := Erdos366Three.order_dvd_prime_minus_one hne
  rw [ho] at h
  exact hv.trans (Erdos366Three.term_divides hx h)

/-- For a cube as the sixth-power base, both coprime factors force a fourth
power in a Fermat congruence. Their orders distinguish the two primes. -/
theorem fourth_powers_at_eighteenth {x : ℕ} (hx : 2≤x)
    (hf : Nat.Full 3 (x^18+1)) :
    ∃ p q : ℕ, p≠q ∧ p.Prime ∧ q.Prime ∧
      orderOf ((x^3:ℕ):ZMod p)=4 ∧ orderOf ((x^3:ℕ):ZMod q)=12 ∧
      p^4 ∣ x^18+1 ∧ q^4 ∣ x^18+1 ∧
      p^4 ∣ (x^3)^(p-1)-1 ∧ q^4 ∣ (x^3)^(q-1)-1 := by
  let b := x^3
  have hb : 2≤b := one_lt_pow₀ (by omega : 1<x) (by decide)
  have h18 : x^18=b^6 := by dsimp [b]; ring
  rw [h18] at hf ⊢
  obtain ⟨hl,hr⟩ := factors_full hb hf
  obtain ⟨p,hp,hp4⟩ := fourth_of_non_cube (show 0<phiFour b by unfold phiFour; omega)
    hl (four_at_cube_not_cube hx)
  obtain ⟨q,hq,hq4⟩ := fourth_of_non_cube (show 0<phiTwelve b by unfold phiTwelve; omega)
    hr (twelve_at_cube_not_cube hx)
  obtain ⟨pp,hpd,_⟩ := Nat.mem_primeFactors.mp hp
  obtain ⟨pq,hqd,_⟩ := Nat.mem_primeFactors.mp hq
  have op := order_four (even_base hf) pp hpd
  have oq := order_twelve hb pq hqd
  have hn : p≠q := by rintro rfl; rw [op] at oq; contradiction
  have hf1 : phiFour b ∣ b^6+1 := sixth_factorization (by omega : 0<b) ▸ dvd_mul_right _ _
  have hf2 : phiTwelve b ∣ b^6+1 := sixth_factorization (by omega : 0<b) ▸ dvd_mul_left _ _
  exact ⟨p,q,hn,pp,pq,op,oq,hp4.trans hf1,hq4.trans hf2,
    fermat_power (by omega : 0<b) pp (by decide : 0<4) op (hp4.trans (four_dvd (by omega))),
    fermat_power (by omega : 0<b) pq (by decide : 0<12) oq (hq4.trans (twelve_dvd (by omega)))⟩

/-- A pair starting at a twelfth power gives a smaller pair starting at the
fourth power of the same base. -/
theorem twelfth_descends {x : ℕ} (hx : 2≤x) (hf : Nat.Full 3 (x^12+1)) :
    0<x^4 ∧ x^4<x^12 ∧ Nat.Full 3 (x^4) ∧ Nat.Full 3 (x^4+1) := by
  have hb : 2≤x^2 := one_lt_pow₀ (by omega : 1<x) (by decide)
  rw [show 12=2*6 by decide,pow_mul] at hf
  have hh := (factors_full hb hf).1
  refine ⟨pow_pos (by omega) _,Nat.pow_lt_pow_right (by omega : 1<x) (by decide),?_,?_⟩
  · intro p hp
    obtain ⟨pp,hd,_⟩ := Nat.mem_primeFactors.mp hp
    exact (pow_dvd_pow_of_dvd (pp.dvd_of_dvd_pow hd) 3).trans (pow_dvd_pow x (by decide))
  · simpa [phiFour,←pow_mul] using hh

/-- At index zero this is `x^6+1`. Each successive index triples the
exponent of the power. -/
def stage (x j : ℕ) := phiFour (x^(3^(j+1)))

/-- At stage j a cubefull successor requires j+1 distinct prime fourth powers. -/
theorem distinct_fourth_powers {x : ℕ} (hx : 2≤x) (j : ℕ) (hf : Nat.Full 3 (stage x j)) :
    ∃ S : Finset ℕ, S.card=j+1 ∧ ∀ p∈S, p.Prime ∧ p^4 ∣ stage x j := by
  induction j with
  | zero =>
    change Nat.Full 3 (phiFour (x^3)) at hf
    obtain ⟨p,hp,h4⟩ := fourth_of_non_cube (show 0<phiFour (x^3) by unfold phiFour; omega)
      hf (four_at_cube_not_cube hx)
    exact ⟨{p},by simp,by simpa [stage] using And.intro (Nat.prime_of_mem_primeFactors hp) h4⟩
  | succ j ih =>
    let b := x^(3^j)
    let c := b^3
    have hb : 2≤b := one_lt_pow₀ (by omega : 1<x) (by positivity)
    have hc : 2≤c := by
      change 1<b^3
      exact one_lt_pow₀ (show 1<b by omega) (by decide)
    have hold : stage x j = phiFour c := by simp [stage,c,b,pow_succ 3 j,pow_mul]
    have hnew : stage x (j+1) = c^6+1 := by
      dsimp [stage,c,b,phiFour]
      rw [pow_succ 3 (j+1),pow_succ 3 j,pow_mul,pow_mul]
      ring
    rw [hnew] at hf ⊢
    obtain ⟨hA,hB⟩ := factors_full hc hf
    obtain ⟨S,hcard,hS⟩ := ih (hold ▸ hA)
    obtain ⟨q,hq,h4⟩ := fourth_of_non_cube (show 0<phiTwelve c by unfold phiTwelve; omega)
      hB (twelve_at_cube_not_cube hb)
    obtain ⟨pq,hqd,_⟩ := Nat.mem_primeFactors.mp hq
    have ha : phiFour c ∣ c^6+1 := sixth_factorization (by omega : 0<c) ▸ dvd_mul_right _ _
    have hb' : phiTwelve c ∣ c^6+1 := sixth_factorization (by omega : 0<c) ▸ dvd_mul_left _ _
    have hn : q∉S := by
      intro h
      have hd := (dvd_pow_self q (by decide : 4≠0)).trans (hS q h).2
      rw [hold] at hd
      exact pq.ne_one (Nat.eq_one_of_dvd_coprimes (coprime_factors hc) hd hqd)
    refine ⟨insert q S,by rw [Finset.card_insert_of_notMem hn,hcard],?_⟩
    intro p hp
    rcases Finset.mem_insert.mp hp with rfl|hp
    · exact ⟨pq,h4.trans hb'⟩
    · obtain ⟨pp,hd⟩ := hS p hp
      exact ⟨pp,hd.trans (hold ▸ ha)⟩

end Erdos366Sixth

#print axioms Erdos366Sixth.twelfth_descends
#print axioms Erdos366Sixth.few_primes_force_power
#print axioms Erdos366Sixth.fourth_powers_at_eighteenth
#print axioms Erdos366Sixth.distinct_fourth_powers
