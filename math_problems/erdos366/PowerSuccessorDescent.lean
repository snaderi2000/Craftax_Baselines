import ThreePowerNeighbors
import Mathlib.NumberTheory.Fermat
import Mathlib.NumberTheory.Multiplicity
import Mathlib.Tactic.Linarith

/-!
# Removing an odd prime from the exponent of a power with a cubefull successor

If the smaller successor fails, exactly one prime can cause the failure.
It is the removed prime, appearing twice before the removal is reversed
and three times afterwards. Prime divisors of an exponent retainable in a
least pair are thus constrained by the power of two in that exponent.
-/

namespace Erdos366PowerDescent

open Nat (pow_dvd_iff_le_padicValNat)

private theorem two_cubes_descend {b m : ℕ} (hm : Odd m) (hb : 2 ∣ b+1)
    (h : 2^3 ∣ b^m+1) : 2^3 ∣ b+1 := by
  have hb8 : b%8=1 ∨ b%8=3 ∨ b%8=5 ∨ b%8=7 := by omega
  have hs : b^2 ≡ 1 [MOD 8] := by
    change b^2%8=1
    rw [Nat.pow_mod]
    rcases hb8 with h|h|h|h <;> rw [h]
  obtain ⟨t,ht⟩ := hm
  have he : b^m ≡ b [MOD 8] := by
    rw [ht,pow_succ,pow_mul]
    simpa using (hs.pow t).mul_right b
  change b^m%8=b%8 at he
  change 8 ∣ b^m+1 at h
  change 8 ∣ b+1
  omega

/-- If an odd prime cannot be removed, the deficient prime and its two
multiplicities are determined exactly. -/
theorem prime_removal {b p : ℕ} (hp : p.Prime) (ho : Odd p)
    (hf : Nat.Full 3 (b^p+1)) (hfail : ¬Nat.Full 3 (b+1)) :
    p ∣ b+1 ∧ padicValNat p (b+1)=2 ∧ padicValNat p (b^p+1)=3 := by
  unfold Nat.Full at hfail
  push Not at hfail
  obtain ⟨q,hq,hbad⟩ := hfail
  obtain ⟨hq',hd,_⟩ := Nat.mem_primeFactors.mp hq
  have hdiv : b+1 ∣ b^p+1 := by simpa using ho.nat_add_dvd_pow_add_pow b 1
  have hbig := hf q (Nat.mem_primeFactors.mpr ⟨hq',hd.trans hdiv,by omega⟩)
  by_cases h2 : q=2
  · subst q
    exact (hbad (two_cubes_descend ho hd hbig)).elim
  have : Fact q.Prime := ⟨hq'⟩
  have hqb : ¬q ∣ b := fun h => hq'.not_dvd_one ((Nat.dvd_add_iff_right h).mpr hd)
  have hv : padicValNat q (b^p+1) = padicValNat q (b+1) + padicValNat q p := by
    simpa using padicValNat.pow_add_pow (y:=1) (hq'.odd_of_ne_two h2) hd hqb ho
  have hlow : ¬3≤padicValNat q (b+1) :=
    fun h => hbad ((pow_dvd_iff_le_padicValNat hq'.ne_one (by omega)).mpr h)
  have hhi : 3≤padicValNat q (b^p+1) := (pow_dvd_iff_le_padicValNat hq'.ne_one (by omega)).mp hbig
  by_cases he : q=p
  · subst q
    rw [padicValNat.self hp.one_lt] at hv
    exact ⟨hd,by omega,by omega⟩
  · have hnd : ¬q ∣ p := fun h => he ((Nat.prime_dvd_prime_iff_eq hq' hp).mp h)
    rw [padicValNat.eq_zero_of_not_dvd hnd] at hv
    omega

/-- The same valuation obstruction for the predecessor of a power. -/
theorem minus_prime_removal {b p : ℕ} (hb : 1<b) (hp : p.Prime) (ho : Odd p)
    (hf : Nat.Full 3 (b^p-1)) (hfail : ¬Nat.Full 3 (b-1)) :
    p ∣ b-1 ∧ padicValNat p (b-1)=2 ∧ padicValNat p (b^p-1)=3 := by
  unfold Nat.Full at hfail
  push Not at hfail
  obtain ⟨q,hq,hbad⟩ := hfail
  obtain ⟨pq,hd,_⟩ := Nat.mem_primeFactors.mp hq
  have hdiv : b-1 ∣ b^p-1 := by
    simpa only [pow_one] using Erdos366Three.term_divides (b:=b) (d:=1)
      (by omega) (one_dvd p)
  have hb' : 1<b^p := one_lt_pow₀ hb hp.ne_zero
  have hbig := hf q (Nat.mem_primeFactors.mpr ⟨pq,hd.trans hdiv,by omega⟩)
  have he : q=p := by
    by_contra h
    exact hbad (Erdos366Three.cube_descends pq (by omega) hd
      (fun hq => h ((Nat.prime_dvd_prime_iff_eq pq hp).mp hq)) hbig)
  subst q
  have : Fact p.Prime := ⟨hp⟩
  have hmod := ((Nat.modEq_iff_dvd' hb.le).mpr hd).symm
  have hnd : ¬p ∣ b := fun h => hp.not_dvd_one ((hmod.dvd_iff (dvd_refl p)).mp h)
  have hv := padicValNat.pow_sub_pow (y:=1) ho hb hd hnd hp.ne_zero
  rw [one_pow,padicValNat.self hp.one_lt] at hv
  have hlow : ¬3≤padicValNat p (b-1) :=
    fun h => hbad ((pow_dvd_iff_le_padicValNat hp.ne_one (by omega)).mpr h)
  have hhi := (pow_dvd_iff_le_padicValNat hp.ne_one (by omega)).mp hbig
  exact ⟨hd,by omega,by omega⟩

private theorem power_full {a k : ℕ} (hk : 3≤k) : Nat.Full 3 (a^k) := by
  intro q hq
  obtain ⟨pp,hd,_⟩ := Nat.mem_primeFactors.mp hq
  exact (pow_dvd_pow_of_dvd (pp.dvd_of_dvd_pow hd) 3).trans (pow_dvd_pow a hk)

/-- Either the displayed smaller power gives a pair, or the removed prime
has the specified order restriction and occurs exactly cubed upstairs. -/
theorem smaller_pair_or_prime {a s m p : ℕ} (ha : 1<a) (hs : 2≤s) (hm : 0<m)
    (hp : p.Prime) (ho : Odd p) (hf : Nat.Full 3 ((a^(2^s*m))^p+1)) :
    (0<a^(2^s*m) ∧ a^(2^s*m)<(a^(2^s*m))^p ∧
        Nat.Full 3 (a^(2^s*m)) ∧ Nat.Full 3 (a^(2^s*m)+1)) ∨
    (2^(s+1) ∣ p-1 ∧ p ∣ a^(2^s*m)+1 ∧
        padicValNat p (a^(2^s*m)+1)=2 ∧ padicValNat p ((a^(2^s*m))^p+1)=3) := by
  have hfour : 4≤2^s := Nat.pow_le_pow_right (by decide : 0<2) hs
  have hk : 3≤2^s*m := by nlinarith [Nat.mul_le_mul_left (2^s) hm]
  have hb : 1<a^(2^s*m) := one_lt_pow₀ ha (by omega)
  by_cases hl : Nat.Full 3 (a^(2^s*m)+1)
  · left
    have hstrict : (a^(2^s*m))^1<(a^(2^s*m))^p := Nat.pow_lt_pow_right hb hp.one_lt
    exact ⟨by omega,by simpa using hstrict,power_full hk,hl⟩
  · right
    obtain ⟨hd,hlv,hbv⟩ := prime_removal hp ho hf hl
    have hd' : p ∣ (a^m)^(2^s)+1 := by rwa [←pow_mul,Nat.mul_comm m]
    have hne : p≠2 := fun h => by subst p; exact (by decide : ¬Odd 2) ho
    obtain ⟨u,hu⟩ := Nat.pow_pow_add_primeFactors_one_lt hp hne hd'
    exact ⟨⟨u,by rw [hu,Nat.add_sub_cancel,Nat.mul_comm]⟩,hd,hlv,hbv⟩

private theorem prime_square_mod (a : ℕ) {p : ℕ} (hp : p.Prime) :
    a^(p^2) ≡ a [MOD p] := by
  have : Fact p.Prime := ⟨hp⟩
  apply (ZMod.natCast_eq_natCast_iff _ _ _).mp
  simp

/-- For every odd prime p an upper neighbor of a p³-th power descends to the
upper neighbor of the p²-th power of the same base. -/
theorem plus_prime_cube_descends (a : ℕ) {p : ℕ} (hp : p.Prime) (ho : Odd p)
    (hf : Nat.Full 3 (a^(p^3)+1)) : Nat.Full 3 (a^(p^2)+1) := by
  by_contra hfail
  rw [show p^3=p^2*p by ring,pow_mul] at hf
  obtain ⟨hd,hval,_⟩ := prime_removal hp ho hf hfail
  have hm := (prime_square_mod a hp).add_right 1
  have hd0 : p ∣ a+1 := (hm.dvd_iff (dvd_refl p)).mp hd
  have hna : ¬p ∣ a := fun h => hp.not_dvd_one ((Nat.dvd_add_iff_right h).mpr hd0)
  have : Fact p.Prime := ⟨hp⟩
  have hv := padicValNat.pow_add_pow (x:=a) (y:=1) ho hd0 hna (ho.pow (n:=2))
  rw [one_pow,padicValNat.prime_pow] at hv
  have hh : 1≤padicValNat p (a+1) :=
    (pow_dvd_iff_le_padicValNat hp.ne_one (by omega)).mp (by simpa only [pow_one] using hd0)
  omega

/-- For the lower neighbor the descent also holds at the prime two. -/
theorem minus_prime_cube_descends {a p : ℕ} (ha : 1<a) (hp : p.Prime)
    (hf : Nat.Full 3 (a^(p^3)-1)) : Nat.Full 3 (a^(p^2)-1) := by
  intro q hq
  obtain ⟨pq,hd,_⟩ := Nat.mem_primeFactors.mp hq
  have ha' : 0<a := by omega
  have hb : 1<a^(p^2) := one_lt_pow₀ ha (pow_ne_zero _ hp.ne_zero)
  have ht : 1<(a^(p^2))^p := one_lt_pow₀ hb hp.ne_zero
  rw [show p^3=p^2*p by ring,pow_mul] at hf
  have hdiv : a^(p^2)-1 ∣ (a^(p^2))^p-1 := by
    simpa only [pow_one] using Erdos366Three.term_divides (b:=a^(p^2))
      (d:=1) (k:=p) (by omega) (one_dvd p)
  have hbig := hf q (Nat.mem_primeFactors.mpr ⟨pq,hd.trans hdiv,by omega⟩)
  by_cases he : q=p
  · subst q
    have hm := prime_square_mod a hp
    have hB : a^(p^2) ≡ 1 [MOD p] := ((Nat.modEq_iff_dvd' hb.le).mpr hd).symm
    have hA := hm.symm.trans hB
    have hd0 := (Nat.modEq_iff_dvd' ha.le).mp hA.symm
    by_cases h2 : p=2
    · subst p
      have hr : a%8=1 ∨ a%8=3 ∨ a%8=5 ∨ a%8=7 := by omega
      have heq : a^4%8=1 := by
        rw [Nat.pow_mod]
        rcases hr with h|h|h|h <;> rw [h]
      change 8 ∣ a^4-1
      omega
    · have : Fact p.Prime := ⟨hp⟩
      have hna : ¬p ∣ a := fun h => hp.not_dvd_one ((hA.dvd_iff (dvd_refl p)).mp h)
      have hv := padicValNat.pow_sub_pow (y:=1) (hp.odd_of_ne_two h2) ha hd0 hna
        (pow_ne_zero 2 hp.ne_zero)
      rw [one_pow,padicValNat.prime_pow] at hv
      have hh : 1≤padicValNat p (a-1) :=
        (pow_dvd_iff_le_padicValNat hp.ne_one (by omega)).mp (by simpa only [pow_one] using hd0)
      exact (pow_dvd_iff_le_padicValNat hp.ne_one (by omega)).mpr (by omega)
  · exact Erdos366Three.cube_descends pq (by omega) hd
      (fun h => he ((Nat.prime_dvd_prime_iff_eq pq hp).mp h)) hbig

/-- The existence statement of Erdős 366 is equivalent to one with
explicit restrictions on every perfect-power representation of its endpoints. -/
theorem consecutive_iff_restricted_powers :
    (∃ n>0, Nat.Full 3 n ∧ Nat.Full 3 (n+1)) ↔
    ∃ n>0, Nat.Full 3 n ∧ Nat.Full 3 (n+1) ∧
      (∀ a p : ℕ, 1<a → p.Prime → n+1≠a^(p^3)) ∧
      (∀ a p : ℕ, 1<a → p.Prime → Odd p → n≠a^(p^3)) ∧
      (∀ a k p : ℕ, 1<a → 3≤k → p.Prime → Odd p → n=(a^k)^p →
        p ∣ n+1 ∧ padicValNat p (n+1)=3) ∧
      (∀ a k p : ℕ, 1<a → 3≤k → p.Prime → Odd p → n+1=(a^k)^p →
        p ∣ n ∧ padicValNat p n=3) ∧
      (∀ a s m p : ℕ, 1<a → 2≤s → 0<m → p.Prime → Odd p → n=(a^(2^s*m))^p →
        2^(s+1) ∣ p-1 ∧ padicValNat p (n+1)=3) := by
  constructor
  · intro h
    classical
    let n := Nat.find h
    obtain ⟨hn,hl,hr⟩ : 0<n ∧ Nat.Full 3 n ∧ Nat.Full 3 (n+1) := Nat.find_spec h
    have least {v : ℕ} (hv : 0<v) (hL : Nat.Full 3 v) (hR : Nat.Full 3 (v+1)) : n≤v :=
      Nat.find_min' h ⟨hv,hL,hR⟩
    refine ⟨n,hn,hl,hr,?_,?_,?_,?_,?_⟩
    · intro a p ha hp he
      have hp2 := hp.two_le
      have hk : 3≤p^2 := by nlinarith
      have hroot : 1<a^(p^2) := one_lt_pow₀ ha (pow_ne_zero _ hp.ne_zero)
      have hlt := Nat.pow_lt_pow_right ha (Nat.pow_lt_pow_right hp.one_lt (by decide : 2<3))
      have hf : Nat.Full 3 (a^(p^3)-1) := by rwa [←he,Nat.add_sub_cancel]
      have hsmall := minus_prime_cube_descends ha hp hf
      have hsmall' : Nat.Full 3 (a^(p^2)-1+1) := by
        rw [Nat.sub_add_cancel hroot.le]
        exact power_full hk
      have hmin := least (by omega) hsmall hsmall'
      omega
    · intro a p ha hp ho he
      have hp2 := hp.two_le
      have hk : 3≤p^2 := by nlinarith
      have hf := plus_prime_cube_descends a hp ho (he ▸ hr)
      have hmin := least (pow_pos (by omega : 0<a) _) (power_full hk) hf
      have hlt := Nat.pow_lt_pow_right ha (Nat.pow_lt_pow_right hp.one_lt (by decide : 2<3))
      omega
    · intro a k p ha hk hp ho he
      have hb : 1<a^k := one_lt_pow₀ ha (by omega)
      have hs : a^k<(a^k)^p := by simpa using
        (Nat.pow_lt_pow_right hb hp.one_lt : (a^k)^1<(a^k)^p)
      have hfail : ¬Nat.Full 3 (a^k+1) := by
        intro hv
        have := least (by omega) (power_full hk) hv
        omega
      obtain ⟨hd,_,hh⟩ := prime_removal hp ho (he ▸ hr) hfail
      have hdiv : a^k+1 ∣ (a^k)^p+1 := by simpa using ho.nat_add_dvd_pow_add_pow (a^k) 1
      exact he ▸ ⟨hd.trans hdiv,hh⟩
    · intro a k p ha hk hp ho he
      have hb : 1<a^k := one_lt_pow₀ ha (by omega)
      have hs : a^k<(a^k)^p := by simpa using
        (Nat.pow_lt_pow_right hb hp.one_lt : (a^k)^1<(a^k)^p)
      have hf : Nat.Full 3 ((a^k)^p-1) := by rwa [←he,Nat.add_sub_cancel]
      have hfail : ¬Nat.Full 3 (a^k-1) := by
        intro hv
        have hR : Nat.Full 3 (a^k-1+1) := by rw [Nat.sub_add_cancel hb.le]; exact power_full hk
        have := least (by omega) hv hR
        omega
      obtain ⟨hd,_,hh⟩ := minus_prime_removal hb hp ho hf hfail
      have hdiv : a^k-1 ∣ (a^k)^p-1 := by
        simpa only [pow_one] using Erdos366Three.term_divides (b:=a^k) (d:=1)
          (by omega) (one_dvd p)
      have hn' : (a^k)^p-1=n := by omega
      exact hn' ▸ ⟨hd.trans hdiv,hh⟩
    · intro a s m p ha hs hm hp ho he
      rcases smaller_pair_or_prime ha hs hm hp ho (he ▸ hr) with
        ⟨hpos,hlt,hL,hR⟩ | ⟨hd,_,_,hv⟩
      · have hmin := least hpos hL hR
        omega
      · exact ⟨hd,he ▸ hv⟩
  · rintro ⟨n,hn,hl,hr,_⟩
    exact ⟨n,hn,hl,hr⟩

end Erdos366PowerDescent

#print axioms Erdos366PowerDescent.prime_removal
#print axioms Erdos366PowerDescent.smaller_pair_or_prime
#print axioms Erdos366PowerDescent.plus_prime_cube_descends
#print axioms Erdos366PowerDescent.minus_prime_cube_descends
#print axioms Erdos366PowerDescent.consecutive_iff_restricted_powers
