import PellIndices
import Mathlib.Algebra.Ring.GeomSum
import Mathlib.GroupTheory.OrderOfElement

/-!
# Consecutive cubefull pairs with one member a power of three

A cubefull neighbor above a power of three is impossible modulo eight.
A cubefull pair just below a power of three would give distinct primes from
both odd factors of `3^(2*p)-1`, where `p` is the largest prime divisor of
the exponent. Each would satisfy Fermat's congruence modulo its cube.
-/

namespace Erdos366Three

private theorem power_one {b d q : ℕ} (hb : 0<b) :
    q ∣ b^d-1 ↔ b^d ≡ 1 [MOD q] :=
  (Nat.modEq_iff_dvd' (show 1≤b^d from pow_pos hb d)).symm.trans Nat.ModEq.comm

theorem term_divides {b d k : ℕ} (hb : 0<b) (h : d ∣ k) : b^d-1 ∣ b^k-1 := by
  obtain ⟨t,rfl⟩ := h
  rw [pow_mul,←geom_sum_mul_of_one_le (show 1≤b^d from pow_pos hb d)]
  exact dvd_mul_left _ _

theorem cube_descends {q b t : ℕ} (hq : q.Prime) (hb : 0<b) (hd : q ∣ b-1)
    (ht : ¬q ∣ t) (h3 : q^3 ∣ b^t-1) : q^3 ∣ b-1 := by
  have hmod : b ≡ 1 [MOD q] := ((Nat.modEq_iff_dvd' hb).mpr hd).symm
  have gs (s : ℕ) : (∑ i∈Finset.range s,b^i) ≡ s [MOD q] := by
    induction s with
    | zero => simpa only [Finset.sum_range_zero] using (show (0 : ℕ) ≡ 0 [MOD q] from rfl)
    | succ s ih =>
      rw [Finset.sum_range_succ]
      simpa using ih.add (hmod.pow s)
  have hcop := hq.coprime_iff_not_dvd.mpr (fun h => ht (((gs t).dvd_iff (dvd_refl _)).mp h))
  rw [←geom_sum_mul_of_one_le hb] at h3
  exact (hcop.pow_left 3).dvd_of_dvd_mul_left h3

private theorem cube_at_divisor {k d q : ℕ} (hk : 0<k) (hq : q.Prime)
    (hf : Nat.Full 3 (3^k-1)) (hdk : d ∣ k) (hqd : q ∣ 3^d-1) (hqk : ¬q ∣ k) :
    q^3 ∣ 3^d-1 := by
  have hqk' := hqd.trans (term_divides (by decide : 0<3) hdk)
  have hgt := one_lt_pow₀ (by decide : 1<(3:ℕ)) hk.ne'
  have h3 := hf q (Nat.mem_primeFactors.mpr ⟨hq,hqk',by omega⟩)
  obtain ⟨s,hs⟩ := hdk
  have hqs : ¬q ∣ s := fun h => hqk (hs ▸ dvd_mul_of_dvd_right h d)
  rw [hs,pow_mul] at h3
  exact cube_descends hq (by positivity) hqd hqs h3

theorem order_dvd_prime_minus_one {q : ℕ} [Fact q.Prime] {a : ZMod q} (ha : a≠0) :
    orderOf a ∣ q-1 := by
  let h := isUnit_iff_ne_zero.mpr ha
  have hd := orderOf_dvd_natCard h.unit
  rwa [←orderOf_units,h.unit_spec,Nat.card_units,Nat.card_eq_fintype_card,ZMod.card] at hd

private theorem exceptional {k q : ℕ} (hk : 0<k) (hq : q.Prime) (h3q : 3<q)
    (hf : Nat.Full 3 (3^k-1)) (hd : q ∣ 3^k-1) (hnot : ¬q ∣ k) :
    q^3 ∣ 3^(q-1)-1 := by
  have hgt := one_lt_pow₀ (by decide : 1<(3:ℕ)) hk.ne'
  have h3 := hf q (Nat.mem_primeFactors.mpr ⟨hq,hd,by omega⟩)
  have hlarge := h3.trans (term_divides (by decide : 0<3) (Nat.dvd_mul_left k (q-1)))
  rw [pow_mul] at hlarge
  have : Fact q.Prime := ⟨hq⟩
  have hn : (3 : ZMod q)≠0 := by
    intro h
    have hdq := (ZMod.natCast_eq_zero_iff 3 q).mp (by simpa using h)
    have := Nat.le_of_dvd (by decide : 0<3) hdq
    omega
  have hfq := orderOf_dvd_iff_pow_eq_one.mp (order_dvd_prime_minus_one hn)
  have heq : ((3^(q-1) : ℕ) : ZMod q) = ((1 : ℕ) : ZMod q) := by simpa using hfq
  exact cube_descends hq (by positivity) ((power_one (by decide : 0<3)).mpr
    ((ZMod.natCast_eq_natCast_iff _ _ _).mp heq)) hnot hlarge

private theorem even_mod_eight (j : ℕ) : 3^(2*j) ≡ 1 [MOD 8] := by
  simpa [pow_mul] using (show (3:ℕ)^2 ≡ 1 [MOD 8] by decide).pow j

private theorem odd_mod_eight (j : ℕ) : 3^(2*j+1) ≡ 3 [MOD 8] := by
  simpa [pow_succ] using (even_mod_eight j).mul_right 3

private theorem residue_of_three_pow (k : ℕ) : 3^k%8=1 ∨ 3^k%8=3 := by
  rcases Nat.even_or_odd k with ⟨j,hj⟩ | ⟨j,hj⟩
  · exact Or.inl (by rw [show k=2*j by omega]; exact even_mod_eight j)
  · exact Or.inr (hj ▸ odd_mod_eight j)

/-- The upper neighbor of every power of three fails at the prime two. -/
theorem no_cubefull_above_three_power (k : ℕ) : ¬ Nat.Full 3 (3^k+1) := by
  intro hf
  have hm := residue_of_three_pow k
  have hdiv : 2 ∣ 3^k+1 := by omega
  have h8 := hf 2 (Nat.mem_primeFactors.mpr ⟨Nat.prime_two,hdiv,by omega⟩)
  change 8 ∣ 3^k+1 at h8
  omega

private theorem exponent_shape {k : ℕ} (hk : 2<k) (hf : Nat.Full 3 (3^k-1)) :
    2 ∣ k ∧ ∃ p>2, p.Prime ∧ p ∣ k ∧ ∀ r : ℕ, r.Prime → r ∣ k → r≤p := by
  have hgt := one_lt_pow₀ (by decide : 1<(3:ℕ)) (show k≠0 by omega)
  have hm := residue_of_three_pow k
  have hdiv : 2 ∣ 3^k-1 := by omega
  have h8 := hf 2 (Nat.mem_primeFactors.mpr ⟨Nat.prime_two,hdiv,by omega⟩)
  change 8 ∣ 3^k-1 at h8
  have heven : 2 ∣ k := by
    rcases Nat.even_or_odd k with ⟨j,hj⟩ | ⟨j,hj⟩
    · exact ⟨j,by omega⟩
    · have hbad : 3^k%8=3 := hj ▸ odd_mod_eight j
      omega
  obtain ⟨o,ho⟩ : ∃ o∈k.primeFactors, 2<o := by
    by_cases h4 : 4 ∣ k
    · have h5 : 5 ∣ k := by
        by_contra hbad
        have h := cube_at_divisor (by omega : 0<k) Nat.prime_five hf h4 (by decide) hbad
        exact (by decide : ¬5^3 ∣ 3^4-1) h
      exact ⟨5,Nat.mem_primeFactors.mpr ⟨Nat.prime_five,h5,by omega⟩,by decide⟩
    · obtain ⟨s,hs⟩ := heven
      obtain ⟨p,hp,hps⟩ := Nat.exists_prime_and_dvd (show s≠1 by omega)
      have hp2 : p≠2 := by
        intro he
        subst p
        obtain ⟨t,ht⟩ := hps
        exact h4 ⟨t,by omega⟩
      exact ⟨p,Nat.mem_primeFactors.mpr ⟨hp,hps.trans ⟨2,by omega⟩,by omega⟩,
        by have := hp.two_le; omega⟩
  let P := k.primeFactors.max' ⟨o,ho.1⟩
  have hP : P∈k.primeFactors := Finset.max'_mem _ _
  have hbo : o≤P := Finset.le_max' _ _ ho.1
  have hmax (r : ℕ) (hr : r.Prime) (hd : r ∣ k) : r≤P :=
    Finset.le_max' _ _ (Nat.mem_primeFactors.mpr ⟨hr,hd,by omega⟩)
  exact ⟨heven,P,by omega,(Nat.mem_primeFactors.mp hP).1,(Nat.mem_primeFactors.mp hP).2.1,hmax⟩

private theorem prime_above_index {p q : ℕ} (hp : p.Prime) (hq : q.Prime) (ho : q≠2)
    (hd : q ∣ 3^(2*p)-1) : p<q := by
  have : Fact q.Prime := ⟨hq⟩
  have hpw : (3 : ZMod q)^(2*p)=1 := by
    exact_mod_cast (ZMod.natCast_eq_natCast_iff _ _ _).mpr ((power_one (by decide : 0<3)).mp hd)
  have hne : (3 : ZMod q)^2≠1 := by
    intro h
    have hh : ((9 : ℕ) : ZMod q)=(1 : ℕ) := by convert h using 1 <;> norm_num
    have h8 : q ∣ 8 := (Nat.modEq_iff_dvd' (by decide : 1≤9)).mp
      ((ZMod.natCast_eq_natCast_iff _ _ _).mp hh).symm
    exact ho ((Nat.prime_dvd_prime_iff_eq hq Nat.prime_two).mp
      (hq.dvd_of_dvd_pow (show q ∣ 2^3 from h8)))
  rw [pow_mul] at hpw
  have horder := ((Nat.dvd_prime hp).mp (orderOf_dvd_of_pow_eq_one hpw)).resolve_left
    (fun h => hne (orderOf_eq_one_iff.mp h))
  have hu : (3 : ZMod q)^2≠0 := by
    intro h
    rw [h,zero_pow hp.ne_zero] at hpw
    exact zero_ne_one hpw
  have hq1 := order_dvd_prime_minus_one hu
  rw [horder] at hq1
  have hqpos := hq.two_le
  have := Nat.le_of_dvd (show 0<q-1 by omega) hq1
  omega

/-- The two distinct primes have `3^p = 1` and `3^p = -1` respectively modulo
the prime. Both must satisfy the base-three Fermat congruence modulo its cube. -/
theorem two_cube_congruences {k : ℕ} (hk : 2<k) (hf : Nat.Full 3 (3^k-1)) :
    ∃ p>2, p.Prime ∧ p ∣ k ∧
      ∃ q r : ℕ, q≠r ∧ p<q ∧ p<r ∧ q.Prime ∧ r.Prime ∧
        q ∣ 3^p-1 ∧ r ∣ 3^p+1 ∧ q^3 ∣ 3^(q-1)-1 ∧ r^3 ∣ 3^(r-1)-1 := by
  obtain ⟨h2,p,hp2,hp,hpk,hmax⟩ := exponent_shape hk hf
  obtain ⟨j,hj⟩ := hp.odd_of_ne_two (by omega)
  have hm : 3^p%8=3 := hj ▸ odd_mod_eight j
  let a := (3^p-1)/2
  let b := (3^p+1)/4
  have hge : 27 ≤ (3:ℕ)^p := Nat.pow_le_pow_right (by decide : 0<3) hp2
  have ha : 3^p=2*a+1 := by dsimp [a]; omega
  have hb : 3^p+1=4*b := by dsimp [b]; omega
  obtain ⟨q,hq,hqa⟩ := Nat.exists_prime_and_dvd (show a≠1 by omega)
  obtain ⟨r,hr,hrb⟩ := Nat.exists_prime_and_dvd (show b≠1 by omega)
  have hq2 : q≠2 := by rintro rfl; omega
  have hr2 : r≠2 := by rintro rfl; omega
  have hqm : q ∣ 3^p-1 := by rw [ha]; simpa using dvd_mul_of_dvd_right hqa 2
  have hrp : r ∣ 3^p+1 := hb ▸ dvd_mul_of_dvd_right hrb 4
  have heq : (3:ℕ)^(2*p)-1=(3^p-1)*(3^p+1) := by
    rw [Nat.mul_comm 2 p,pow_mul,ha]
    simp
    ring_nf
    omega
  have hqd : q ∣ 3^(2*p)-1 := heq ▸ dvd_mul_of_dvd_left hqm _
  have hrd : r ∣ 3^(2*p)-1 := heq ▸ dvd_mul_of_dvd_right hrp _
  have hgtq := prime_above_index hp hq hq2 hqd
  have hgtr := prime_above_index hp hr hr2 hrd
  have hdk := ((Nat.coprime_primes Nat.prime_two hp).mpr (by omega)).mul_dvd_of_dvd_of_dvd h2 hpk
  have build (v : ℕ) (hv : v.Prime) (hgt : p<v) (hd : v ∣ 3^(2*p)-1) :
      v^3 ∣ 3^(v-1)-1 := by
    have h3 : 3<v := by have := hp.two_le; omega
    exact exceptional (by omega) hv h3 hf (hd.trans (term_divides (by decide) hdk))
      (fun h => (not_le_of_gt hgt) (hmax v hv h))
  have hne : q≠r := by
    intro h
    subst r
    have hh : q ∣ (3^p-1)+2 := by simpa [ha,Nat.add_assoc] using hrp
    have hd : q ∣ 2 := (Nat.dvd_add_iff_right hqm).mpr hh
    exact hq2 ((Nat.prime_dvd_prime_iff_eq hq Nat.prime_two).mp hd)
  exact ⟨p,hp2,hp,hpk,q,r,hne,hgtq,hgtr,hq,hr,hqm,hrp,build q hq hgtq hqd,build r hr hgtr hrd⟩

end Erdos366Three

#print axioms Erdos366Three.no_cubefull_above_three_power
#print axioms Erdos366Three.two_cube_congruences
