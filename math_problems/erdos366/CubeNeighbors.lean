import FormalConjecturesForMathlib.Data.Nat.Full
import Mathlib.Tactic.Ring

/-!
# Testing a neighbor of a perfect cube

Write Q = t(t+3)+3. The two products tQ and (t+3)Q give the lower
neighbor of (t+1)³ and the upper neighbor of (t+2)³. Their linear
and quadratic factors can share only the prime 3. The last two
theorems give exact tests on two smaller positive numbers in each case.
-/

namespace Erdos366Cube

private theorem full_left {k a b : ℕ} (hc : a.Coprime b) (ha : 0 < a) (hb : 0 < b)
    (hf : k.Full (a*b)) : k.Full a := by
  intro p hm
  obtain ⟨hp, hd, _⟩ := Nat.mem_primeFactors.mp hm
  have hpow := hf p (Nat.mem_primeFactors.mpr
    ⟨hp, dvd_mul_of_dvd_left hd b, Nat.ne_of_gt (Nat.mul_pos ha hb)⟩)
  exact ((Nat.Coprime.of_dvd_left hd hc).pow_left k).dvd_of_dvd_mul_left
    (by simpa [Nat.mul_comm] using hpow)

private theorem full_product (k a b : ℕ) (hc : a.Coprime b) (ha : 0 < a) (hb : 0 < b) :
    k.Full (a*b) ↔ k.Full a ∧ k.Full b := by
  constructor
  · intro h
    exact ⟨full_left hc ha hb h, full_left hc.symm hb ha (by simpa [Nat.mul_comm] using h)⟩
  · rintro ⟨hl, hr⟩ p hm
    obtain ⟨pp, hd, _⟩ := Nat.mem_primeFactors.mp hm
    rcases pp.dvd_mul.mp hd with h | h
    · exact dvd_mul_of_dvd_left (hl p (Nat.mem_primeFactors.mpr ⟨pp,h,ha.ne'⟩)) _
    · exact dvd_mul_of_dvd_right (hr p (Nat.mem_primeFactors.mpr ⟨pp,h,hb.ne'⟩)) _

def quad (t : ℕ) := t*(t+3)+3

def quadAtThree (h : ℕ) := 1+3*h*(h+1)

private theorem before (t : ℕ) : (t+1)^3-1 = t*quad t := by
  have he : (t+1)^3 = t*quad t+1 := by unfold quad; ring
  omega

private theorem after (t : ℕ) : (t+2)^3+1 = (t+3)*quad t := by unfold quad; ring

/-- When 3 does not divide t the original linear and quadratic factors are coprime. -/
theorem ordinary (t : ℕ) (ht : 0 < t) (h3 : ¬3 ∣ t) :
    (Nat.Full 3 ((t+1)^3-1) ↔ Nat.Full 3 t ∧ Nat.Full 3 (quad t)) ∧
    (Nat.Full 3 ((t+2)^3+1) ↔ Nat.Full 3 (t+3) ∧ Nat.Full 3 (quad t)) := by
  have ht3 : t.Coprime 3 := (Nat.prime_three.coprime_iff_not_dvd.mpr h3).symm
  have hl3 : (t+3).Coprime 3 := (Nat.add_coprime_iff_left (dvd_refl 3)).mpr ht3
  have hc1 : t.Coprime (quad t) := by
    simpa [quad, Nat.add_comm (t*(t+3)) 3] using
      (Nat.coprime_add_iff_left (Nat.dvd_mul_right t (t+3))).mpr ht3
  have hc2 : (t+3).Coprime (quad t) := by
    simpa [quad, Nat.add_comm (t*(t+3)) 3] using
      (Nat.coprime_add_iff_left (Nat.dvd_mul_left (t+3) t)).mpr hl3
  rw [before, after]
  exact ⟨full_product 3 _ _ hc1 ht (by unfold quad; omega),
    full_product 3 _ _ hc2 (by omega) (by unfold quad; omega)⟩

/-- When t = 3h, moving a single factor of 3 from Q to the linear factor makes
the two factors coprime. Both equivalences apply to arbitrarily large h. -/
theorem divisible_by_three (h : ℕ) (hh : 0 < h) :
    (Nat.Full 3 ((3*h+1)^3-1) ↔ Nat.Full 3 (9*h) ∧ Nat.Full 3 (quadAtThree h)) ∧
    (Nat.Full 3 ((3*h+2)^3+1) ↔ Nat.Full 3 (9*(h+1)) ∧ Nat.Full 3 (quadAtThree h)) := by
  have step {a : ℕ} (hd : a ∣ 3*h*(h+1)) : a.Coprime (quadAtThree h) :=
    (Nat.coprime_add_iff_left hd).mpr (Nat.coprime_one_right a)
  have h3 : Nat.Coprime 3 (quadAtThree h) :=
    step ((Nat.dvd_mul_right 3 h).trans (Nat.dvd_mul_right _ (h+1)))
  have h9 : Nat.Coprime 9 (quadAtThree h) := h3.pow_left 2
  have hhcop := step ((Nat.dvd_mul_left h 3).trans (Nat.dvd_mul_right _ (h+1)))
  have hscop := step (Nat.dvd_mul_left (h+1) (3*h))
  have he1 : 3*h*quad (3*h) = 9*h*quadAtThree h := by unfold quad quadAtThree; ring
  have he2 : (3*h+3)*quad (3*h) = 9*(h+1)*quadAtThree h := by unfold quad quadAtThree; ring
  rw [before, after, he1, he2]
  exact ⟨full_product 3 _ _ (h9.mul_left hhcop) (by omega) (by unfold quadAtThree; omega),
    full_product 3 _ _ (h9.mul_left hscop) (by omega) (by unfold quadAtThree; omega)⟩

private theorem cube_full (s : ℕ) : Nat.Full 3 (s^3) := by
  intro p hp
  obtain ⟨hprime, hd, _⟩ := Nat.mem_primeFactors.mp hp
  exact pow_dvd_pow_of_dvd (hprime.dvd_of_dvd_pow hd) 3

/-- A hit in either oriented test gives exactly the two fullness properties
from the parent conjecture, with the given cube as one of the endpoints. -/
theorem cube_witness_iff (s : ℕ) (hs : 1 < s) :
    (∃ n : ℕ, 0 < n ∧ Nat.Full 3 n ∧ Nat.Full 3 (n+1) ∧ (n=s^3 ∨ n+1=s^3)) ↔
      Nat.Full 3 (s^3-1) ∨ Nat.Full 3 (s^3+1) := by
  have hs3 : 1 < s^3 := one_lt_pow₀ hs (by decide)
  constructor
  · rintro ⟨n, _, hl, hr, h | h⟩
    · exact Or.inr (h ▸ hr)
    · exact Or.inl ((show n = s^3-1 by omega) ▸ hl)
  · rintro (hl | hr)
    · refine ⟨s^3-1, by omega, hl, ?_, Or.inr (by omega)⟩
      simpa [Nat.sub_add_cancel (by omega : 1 ≤ s^3)] using cube_full s
    · exact ⟨s^3, by omega, cube_full s, hr, Or.inl rfl⟩

end Erdos366Cube
#print axioms Erdos366Cube.ordinary
#print axioms Erdos366Cube.divisible_by_three
#print axioms Erdos366Cube.cube_witness_iff
