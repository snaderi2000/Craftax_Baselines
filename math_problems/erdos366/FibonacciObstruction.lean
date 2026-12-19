import PellIndices
import Mathlib.Data.Nat.Fib.Basic
import Mathlib.Data.Nat.Factorial.Basic

/-!
# Consecutive cubefull pairs with product five times a square

If the positive pairs of this shape are bounded, there are infinitely many
non-Fibonacci-Wieferich primes. The proof uses the sequence
`(9 + 2√20)^m = x_m + y_m√20` and the identity `F_(6m) = 4*y_m`. In the other direction, a fixed finite
certificate forces 145 distinct prime factors in every successful index.
Combined with the published Fibonacci primitive-rank facts, such a pair
implies at least 2^144 distinct Wall–Sun–Sun primes. The primitive-rank
input appears explicitly in `many_wall_primes_of_five_pair`.
-/

namespace Erdos366Pell

private theorem fib_six_steps (k : ℕ) :
    Nat.fib (k+6) = 5*Nat.fib k + 8*Nat.fib (k+1) ∧
    Nat.fib (k+7) = 8*Nat.fib k + 13*Nat.fib (k+1) := by
  have h2 := @Nat.fib_add_two k
  have h3 := @Nat.fib_add_two (k+1)
  have h4 := @Nat.fib_add_two (k+2)
  have h5 := @Nat.fib_add_two (k+3)
  have h6 := @Nat.fib_add_two (k+4)
  have h7 := @Nat.fib_add_two (k+5)
  norm_num [Nat.add_assoc] at h3 h4 h5 h6 h7
  constructor <;> omega

theorem fib_six_mul_coeff (m : ℕ) :
    Nat.fib (6*m) = 4*(coeff 20 (9,2) m).2 ∧
    Nat.fib (6*m+1) = (coeff 20 (9,2) m).1 + 2*(coeff 20 (9,2) m).2 := by
  induction m with
  | zero => decide
  | succ m ih =>
    obtain ⟨h6,h7⟩ := fib_six_steps (6*m)
    rw [Nat.mul_succ, Nat.add_assoc, show 6+1=7 by decide, h6, h7, ih.1, ih.2]
    constructor <;> simp only [coeff, mul] <;> ring

/-- The usual Wall–Sun–Sun test index for primes greater than five. -/
def wallIndex (p : ℕ) : ℕ := if p%5=1 ∨ p%5=4 then p-1 else p+1

private theorem not_dvd_wallIndex {p : ℕ} (hp : 5<p) : ¬ p ∣ wallIndex p := by
  unfold wallIndex
  split
  · intro h
    have := Nat.le_of_dvd (by omega) h
    omega
  · intro h
    have : p ∣ 1 := (Nat.dvd_add_iff_right (dvd_refl p)).mpr h
    have := Nat.le_of_dvd (by decide : 0<1) this
    omega

/-- A failed index yields a prime whose square divides no Fibonacci number
with index coprime to that prime. Small primes are excluded via the factorial. -/
private theorem fib_prime_of_failed_index {B m : ℕ} (hdiv : (B+6).factorial ∣ m)
    (hf : ¬ Nat.Full 3 (pellProduct 5 (9,2) m)) :
    ∃ p>B, 5<p ∧ p.Prime ∧ ∀ e : ℕ, ¬p ∣ e → ¬p^2 ∣ Nat.fib e := by
  obtain ⟨p,hlarge,hp,_,_,hs⟩ := prime_above_factorial_of_failed_index
    (by decide : 9^2=1+4*5*2^2) (by decide) (show 5≤B+6 by omega) hdiv hf
  have hp4 : ¬p ∣ 4 := fun h => (by have := Nat.le_of_dvd (by decide : 0<4) h; omega)
  refine ⟨p,by omega,by omega,hp,?_⟩
  intro e hpe hsq
  have h := hsq.trans (Nat.fib_dvd e (6*e) (Nat.dvd_mul_left e 6))
  rw [(fib_six_mul_coeff e).1, Nat.mul_comm 4] at h
  exact hs e hpe
    (((hp.coprime_iff_not_dvd.mpr hp4).pow_left 2).dvd_of_dvd_mul_right h)

/-- For any two bounds there is either a larger cubefull pair in the field
of discriminant five or a larger non-Fibonacci-Wieferich prime. -/
theorem large_pair_or_non_wall (B H : ℕ) :
    (∃ n>H, ∃ z : ℕ, n*(n+1)=5*z^2 ∧ Nat.Full 3 n ∧ Nat.Full 3 (n+1)) ∨
    (∃ p>B, 5<p ∧ p.Prime ∧ ¬p^2 ∣ Nat.fib (wallIndex p)) := by
  let m := (B+6).factorial * (2*H+3)
  have hfac : 1 ≤ (B+6).factorial := Nat.factorial_pos _
  have hm : 2*H+3 ≤ m := by simpa [m] using Nat.mul_le_mul_right (2*H+3) hfac
  by_cases hf : Nat.Full 3 (pellProduct 5 (9,2) m)
  · obtain ⟨n,_,hx,he,hl,hr⟩ := pair_at_full_index (by decide) (by decide) (by omega) hf
    have hpow : m+1 ≤ 9^m := by
      have aux (k : ℕ) : k+1 ≤ 9^k := by
        induction k with
        | zero => decide
        | succ k ih => rw [pow_succ]; omega
      exact aux m
    have hcoord := x_ge_power 20 9 2 m
    change (coeff 20 (9,2) m).1 = 2*n+1 at hx
    exact Or.inl ⟨n,by omega,_,he,hl,hr⟩
  · obtain ⟨p,hB,h5,hp,ht⟩ := fib_prime_of_failed_index (Nat.dvd_mul_right _ _) hf
    exact Or.inr ⟨p,hB,h5,hp,ht _ (not_dvd_wallIndex h5)⟩

/-- Disproving the exact existence question from Erdős 366 implies that
the non-Fibonacci-Wieferich primes are unbounded. -/
theorem non_wall_primes_of_no_consecutive
    (h : ¬ (∃ n>0, Nat.Full 3 n ∧ Nat.Full 3 (n+1))) (B : ℕ) :
    ∃ p>B, 5<p ∧ p.Prime ∧ ¬p^2 ∣ Nat.fib (wallIndex p) := by
  rcases large_pair_or_non_wall B 0 with ⟨n,hn,_,_,hl,hr⟩ | hp
  · exact (h ⟨n,hn,hl,hr⟩).elim
  · exact hp

/-- Bounded non-Fibonacci-Wieferich primes imply arbitrarily large cubefull pairs in this field. -/
theorem unbounded_pairs_of_bounded_non_wall {B : ℕ}
    (h : ∀ p>B, 5<p → p.Prime → p^2 ∣ Nat.fib (wallIndex p)) (H : ℕ) :
    ∃ n>H, ∃ z : ℕ, n*(n+1)=5*z^2 ∧ Nat.Full 3 n ∧ Nat.Full 3 (n+1) := by
  rcases large_pair_or_non_wall B H with hn | ⟨p,hB,h5,hp,he⟩
  · exact hn
  · exact (he (h p hB h5 hp)).elim


-- Quotient of F_((g+1)*k) by F_(g+1). This recurrence also works at k=0.
private def fibQuotient (g : ℕ) : ℕ → ℕ
  | 0 => 0
  | k+1 => fibQuotient g k * Nat.fib g + Nat.fib ((g+1)*k+1)

private theorem fib_quotient_spec (g k : ℕ) :
    Nat.fib ((g+1)*k)=Nat.fib (g+1)*fibQuotient g k := by
  induction k with
  | zero => simp [fibQuotient]
  | succ k ih =>
    rw [Nat.mul_succ,← Nat.add_assoc,Nat.fib_add,ih,fibQuotient]
    ring

private theorem fib_quotient_mod {p g : ℕ} (h : p ∣ Nat.fib (g+1)) (k : ℕ) :
    (Nat.fib ((g+1)*k+1) : ZMod p) = (Nat.fib g : ZMod p)^k ∧
    (fibQuotient g (k+1) : ZMod p) = (k+1 : ℕ)*(Nat.fib g : ZMod p)^k := by
  have hzero := (ZMod.natCast_eq_zero_iff _ _).mpr h
  induction k with
  | zero => simp [fibQuotient]
  | succ k ih =>
    have hs : (Nat.fib ((g+1)*(k+1)+1) : ZMod p) = (Nat.fib g : ZMod p)^(k+1) := by
      rw [Nat.mul_succ,Nat.fib_add]
      change ((Nat.fib ((g+1)*k)*Nat.fib (g+1) + Nat.fib ((g+1)*k+1)*Nat.fib (g+2) : ℕ) : ZMod p)=_
      rw [Nat.fib_add_two]
      push_cast
      rw [hzero,ih.1,pow_succ]
      ring
    refine ⟨hs,?_⟩
    rw [fibQuotient,Nat.cast_add,Nat.cast_mul,ih.2,hs,pow_succ]
    push_cast
    ring

/-- If a multiple of a Fibonacci index gains a second factor of p, either
the smaller term already had it or the index multiplier is divisible by p. -/
theorem fib_square_descends {p d k : ℕ} (hp : p.Prime) (hd : 0<d)
    (hpd : p ∣ Nat.fib d) (hk : ¬p ∣ k) (hsq : p^2 ∣ Nat.fib (d*k)) :
    p^2 ∣ Nat.fib d := by
  obtain ⟨g,rfl⟩ := Nat.exists_eq_succ_of_ne_zero hd.ne'
  cases k with
  | zero => exact (hk (dvd_zero _)).elim
  | succ k =>
    have : Fact p.Prime := ⟨hp⟩
    have hg : ¬p ∣ Nat.fib g := hp.coprime_iff_not_dvd.mp
      ((Nat.fib_coprime_fib_succ g).symm.of_dvd_left hpd)
    have hq : ¬p ∣ fibQuotient g (k+1) := by
      intro hh
      have hz := (ZMod.natCast_eq_zero_iff _ _).mpr hh
      rw [(fib_quotient_mod hpd k).2] at hz
      have hk' : ((k+1 : ℕ) : ZMod p) ≠ 0 := fun h => hk ((ZMod.natCast_eq_zero_iff _ _).mp h)
      have hg' : (Nat.fib g : ZMod p) ≠ 0 := fun h => hg ((ZMod.natCast_eq_zero_iff _ _).mp h)
      exact (mul_ne_zero hk' (pow_ne_zero _ hg')) hz
    rw [fib_quotient_spec] at hsq
    exact ((hp.coprime_iff_not_dvd.mpr hq).pow_left 2).dvd_of_dvd_mul_right hsq

/-- A successful index forces a square in the smaller Fibonacci term when
the prime divides that term and lies outside the index. -/
theorem fib_rank_square_of_full {m d p : ℕ} (hf : Nat.Full 3 (pellProduct 5 (9,2) m))
    (hp : p.Prime) (h5 : 5<p) (hd : 0<d) (hdm : d ∣ 6*m) (hpd : p ∣ Nat.fib d)
    (hpm : ¬p ∣ 6*m) : p^2 ∣ Nat.fib d := by
  let z := (coeff 20 (9,2) m).2
  have h4 : ¬p ∣ 4 := fun h => (by have := Nat.le_of_dvd (by decide : 0<4) h; omega)
  have h5' : ¬p ∣ 5 := fun h => (by have := Nat.le_of_dvd (by decide : 0<5) h; omega)
  have hfib : Nat.fib (6*m)=4*z := (fib_six_mul_coeff m).1
  have h6 := hpd.trans (Nat.fib_dvd _ _ hdm)
  rw [hfib] at h6
  have hpz := (hp.dvd_mul.mp h6).resolve_left h4
  have hsq : p^2 ∣ z := by
    by_cases hz : z=0
    · simp [hz]
    · exact square_divisor (Nat.pos_of_ne_zero hz) (by decide : 0<5) hp h5' hpz hf
  obtain ⟨k,hk⟩ := hdm
  have hpk : ¬p ∣ k := fun h => hpm (hk ▸ dvd_mul_of_dvd_right h d)
  have hpow : p^2 ∣ Nat.fib (d*k) := by rw [← hk,hfib]; exact dvd_mul_of_dvd_right hsq 4
  exact fib_square_descends hp hd hpd hpk hpow

/-- Any prime larger than five of Fibonacci rank d dividing 6m, outside
the index, is Wall–Sun–Sun if m is successful. The rank inputs are written
as divisibilities so the statement also works for nonprimitive divisors. -/
theorem wall_of_rank_divisor {m d p : ℕ} (hf : Nat.Full 3 (pellProduct 5 (9,2) m))
    (hp : p.Prime) (h5 : 5<p) (hd : 0<d) (hdm : d ∣ 6*m) (hpd : p ∣ Nat.fib d)
    (hpm : ¬p ∣ 6*m) (hde : d ∣ wallIndex p) : p^2 ∣ Nat.fib (wallIndex p) := by
  exact (fib_rank_square_of_full hf hp h5 hd hdm hpd hpm).trans (Nat.fib_dvd _ _ hde)

private def fiveUnit : Pell.Solution₁ 20 := Pell.Solution₁.mk 9 2 (by decide)

private theorem five_fundamental : Pell.IsFundamental fiveUnit := by
  refine ⟨by decide,by decide,?_⟩
  intro v hv
  change 9 ≤ v.x
  by_contra! h
  have he := v.prop_x
  have h2 : v.y^2 < 4 := by nlinarith [mul_nonneg (show 0 ≤ v.x by omega) (show 0 ≤ 8-v.x by omega)]
  have hy : -1 ≤ v.y ∧ v.y ≤ 1 := by constructor <;> by_contra! hh <;> nlinarith [sq_nonneg (v.y-2),sq_nonneg (v.y+2)]
  obtain ⟨hyl,hyu⟩ := hy
  interval_cases v.y <;> interval_cases v.x <;> norm_num at he

/-- Every positive pair with product five times a square occurs in the Fibonacci family. -/
theorem five_pair_index {n z : ℕ} (hn : 0<n) (he : n*(n+1)=5*z^2)
    (hl : Nat.Full 3 n) (hr : Nat.Full 3 (n+1)) :
    ∃ m>0, (coeff 20 (9,2) m).1=2*n+1 ∧ (coeff 20 (9,2) m).2=z ∧
      Nat.Full 3 (pellProduct 5 (9,2) m) := by
  have hcast : (n : ℤ)*((n : ℤ)+1)=5*(z : ℤ)^2 := by exact_mod_cast he
  let point : Pell.Solution₁ 20 := Pell.Solution₁.mk (2*(n : ℤ)+1) z (by nlinarith [hcast])
  obtain ⟨m,hm⟩ := five_fundamental.eq_pow_of_nonneg (a:=point)
    (show 0<2*(n : ℤ)+1 by omega) (show 0≤(z : ℤ) by positivity)
  have coords := nat_pell_coords (d:=20) (a:=9) (b:=2) fiveUnit rfl rfl m
  have hx := (congrArg Pell.Solution₁.x hm).trans coords.1
  have hy := (congrArg Pell.Solution₁.y hm).trans coords.2
  change 2*(n : ℤ)+1=_ at hx
  change (z : ℤ)=_ at hy
  have hx' : (coeff 20 (9,2) m).1=2*n+1 := by exact_mod_cast hx.symm
  have hy' : (coeff 20 (9,2) m).2=z := by exact_mod_cast hy.symm
  have hmpos : 0<m := by
    by_contra! h
    interval_cases m
    simp [coeff] at hx'
    omega
  refine ⟨m,hmpos,hx',hy',?_⟩
  change Nat.Full 3 (5*(coeff 20 (9,2) m).2^2)
  rw [hy',←he]
  exact full_mul hn (Nat.succ_pos n) hl hr

-- Binary powering modulo p^3 keeps every arithmetic check small.
private def indexBits (g : ℕ) := (List.range 14).map (fun i => g.testBit i)

private def bitIndex : List Bool → ℕ
  | [] => 0
  | bit::bits => let g := bitIndex bits; if bit then g+g+1 else g+g

private def reducedPower (q : ℕ) : List Bool → ℕ × ℕ
  | [] => (1,0)
  | bit::bits =>
    let u := reducedPower q bits
    let s := mul 20 u u
    let v := if bit then mul 20 s (9,2) else s
    (v.1 % q,v.2 % q)

private def pairMod (q : ℕ) (u v : ℕ × ℕ) : Prop :=
  u.1 ≡ v.1 [MOD q] ∧ u.2 ≡ v.2 [MOD q]

private theorem mul_mod_pair {q : ℕ} {u v a b : ℕ × ℕ} (h : pairMod q u a) (j : pairMod q v b) :
    pairMod q (mul 20 u v) (mul 20 a b) :=
  ⟨(h.1.mul j.1).add ((h.2.mul_left 20).mul j.2),(h.1.mul j.2).add (h.2.mul j.1)⟩

private theorem reducedPower_correct (q : ℕ) (bits : List Bool) :
    pairMod q (reducedPower q bits) (coeff 20 (9,2) (bitIndex bits)) := by
  induction bits with
  | nil => exact ⟨rfl,rfl⟩
  | cons bit bits ih =>
    have double := mul_mod_pair ih ih
    have addone := mul_mod_pair double (v:=(9,2)) (b:=(9,2)) (by exact ⟨rfl,rfl⟩)
    rw [← coeff_add] at double addone
    cases bit
    · exact ⟨(Nat.mod_modEq _ _).trans double.1,(Nat.mod_modEq _ _).trans double.2⟩
    · exact ⟨(Nat.mod_modEq _ _).trans addone.1,(Nat.mod_modEq _ _).trans addone.2⟩

private def fibAdvance (q : ℕ) (u : ℕ × ℕ) : ℕ → ℕ × ℕ
  | 0 => u
  | r+1 => let v := fibAdvance q u r; (v.2,(v.1+v.2)%q)

private theorem fibAdvance_correct {q k : ℕ} {u : ℕ × ℕ}
    (h : pairMod q u (Nat.fib k,Nat.fib (k+1))) (r : ℕ) :
    pairMod q (fibAdvance q u r) (Nat.fib (k+r),Nat.fib (k+r+1)) := by
  induction r with
  | zero => exact h
  | succ r ih =>
    refine ⟨ih.2,?_⟩
    change _ ≡ Nat.fib (k+r+2) [MOD q]
    rw [Nat.fib_add_two]
    exact (Nat.mod_modEq _ _).trans (ih.1.add ih.2)

/-- A residue of a Fibonacci number, using the binary Pell coefficient
calculation for blocks of six and the usual recurrence for the last terms. -/
def fibonacciResidue (q k : ℕ) : ℕ :=
  let bits := indexBits (k/6)
  if bitIndex bits = k/6 then
    let u := reducedPower q bits
    (fibAdvance q (4*u.2,u.1+2*u.2) (k%6)).1 % q
  else Nat.fib k % q

theorem fibonacciResidue_correct (q k : ℕ) : fibonacciResidue q k ≡ Nat.fib k [MOD q] := by
  simp only [fibonacciResidue]
  split
  · rename_i hb
    have hu := reducedPower_correct q (indexBits (k/6))
    rw [hb] at hu
    have hs := fib_six_mul_coeff (k/6)
    have hv : pairMod q (4*(reducedPower q (indexBits (k/6))).2,
        (reducedPower q (indexBits (k/6))).1+2*(reducedPower q (indexBits (k/6))).2)
        (Nat.fib (6*(k/6)),Nat.fib (6*(k/6)+1)) := by
      rw [hs.1,hs.2]
      exact ⟨hu.2.mul_left 4,hu.1.add (hu.2.mul_left 2)⟩
    have hr := (fibAdvance_correct hv (k%6)).1
    rw [Nat.div_add_mod] at hr
    exact (Nat.mod_modEq _ _).trans hr
  · exact Nat.mod_modEq _ _

private def testProduct (s : ℕ × ℕ) := 5*(reducedPower (s.2^3) (indexBits s.1)).2^2

private theorem testProduct_correct (s : ℕ × ℕ) (hg : bitIndex (indexBits s.1)=s.1) :
    testProduct s ≡ pellProduct 5 (9,2) s.1 [MOD s.2^3] := by
  have h := (reducedPower_correct (s.2^3) (indexBits s.1)).2
  rw [hg] at h
  exact (h.pow 2).mul_left 5

-- For larger certificate primes, one gcd tests all possible least divisors.
private def smallPrime (p : ℕ) : Bool :=
  if p≤141 then decide p.Prime else decide (p<142^2 ∧ p.Coprime (Nat.factorial 141))

private theorem smallPrime_sound {p : ℕ} (h : smallPrime p=true) : p.Prime := by
  unfold smallPrime at h
  split at h
  · exact of_decide_eq_true h
  rename_i hlarge
  obtain ⟨hmax,hcop⟩ := of_decide_eq_true h
  by_contra hn
  have hsq := Nat.minFac_sq_le_self (by omega : 0<p) hn
  have hsmall : p.minFac≤141 := by
    by_contra! hbig
    have := Nat.mul_self_le_mul_self (show 142≤p.minFac by omega)
    rw [sq] at hsq hmax
    omega
  have hprime := Nat.minFac_prime (show p≠1 by omega)
  have hboth := Nat.dvd_gcd (Nat.minFac_dvd p) (Nat.dvd_factorial hprime.pos hsmall)
  exact hprime.not_dvd_one (hcop.gcd_eq_one ▸ hboth)

private def validFiveStep (L : ℕ) (s : ℕ × ℕ) : Bool :=
  smallPrime s.2 && decide (bitIndex (indexBits s.1)=s.1 ∧ s.1 ∣ L ∧ L.Coprime s.2 ∧
    s.2 ∣ testProduct s ∧ ¬s.2^3 ∣ testProduct s)

private def validFiveSteps : ℕ → List (ℕ × ℕ) → Bool
  | _, [] => true
  | L, s::ss => validFiveStep L s && validFiveSteps (L*s.2) ss

private theorem five_steps_sound {m : ℕ} (hf : Nat.Full 3 (pellProduct 5 (9,2) m))
    (ss : List (ℕ × ℕ)) (L : ℕ) (hL : L ∣ m) (hv : validFiveSteps L ss=true) :
    ∀ p∈ss.map Prod.snd, p.Prime ∧ p ∣ m := by
  induction ss generalizing L with
  | nil => simp
  | cons s ss ih =>
    obtain ⟨hs,ht⟩ := Bool.and_eq_true_iff.mp hv
    obtain ⟨hprime,hs⟩ := Bool.and_eq_true_iff.mp hs
    have hp := smallPrime_sound hprime
    obtain ⟨hbits,hg,hcop,hsdiv,hsbad⟩ := of_decide_eq_true hs
    have heq := testProduct_correct s hbits
    have hdiv := (heq.dvd_iff (dvd_pow_self s.2 (by decide : 3 ≠ 0))).mp hsdiv
    have hbad := fun h => hsbad ((heq.dvd_iff (dvd_refl _)).mpr h)
    have hnew := defect_forces_index (by decide : 9^2=1+4*5*2^2) hp hdiv hbad (hg.trans hL) hf
    have hd : s.2 ∣ m := (Nat.dvd_mul_left s.2 s.1).trans hnew
    intro p hmem
    rcases List.mem_cons.mp hmem with rfl | htail
    · exact ⟨hp,hd⟩
    · exact ih (L*s.2) (hcop.mul_dvd_of_dvd_of_dvd hL hd) ht p htail

-- Each entry (g,p) certifies its own prime and divisibility tests. The search
-- that proposed the list is absent from the proof's trusted assumptions.
private def fiveSteps : List (ℕ × ℕ) := 
  [(1,2), (1,5), (5,11), (5,31), (10,41), (22,43), (10,61),
   (22,89), (82,163), (89,179), (11,199), (43,257), (22,307), (155,311),
   (55,331), (179,359), (199,397), (215,431), (31,557), (307,613), (110,661),
   (359,719), (410,821), (163,977), (178,1069), (61,1097), (199,1193), (614,1229),
   (205,1231), (215,1291), (110,1321), (719,1439), (430,1721), (862,1723), (305,1831),
   (310,1861), (1069,2137), (359,2153), (398,2389), (31,2417), (610,2441), (1229,2459),
   (10,2521), (445,2671), (1342,2683), (682,2729), (82,2789), (473,2837), (1439,2879),
   (514,3083), (862,3449), (1790,3581), (613,3677), (89,3739), (1954,3907), (2137,4273),
   (61,4513), (155,4651), (2459,4919), (43,5417), (2759,5519), (310,5581), (2827,5653),
   (410,5741), (326,5869), (610,6101), (3065,6131), (3110,6221), (1630,6521), (1642,6569),
   (86,6709), (3442,6883), (3449,6899), (1193,7159), (3649,7297), (610,7321), (614,7369),
   (3739,7477), (431,7757), (473,8513), (1438,8627), (1438,8629), (4730,9461), (1630,9781),
   (4895,9791), (4919,9839), (110,9901), (1655,9931), (2542,10169), (1723,10337), (5345,10691),
   (1795,10771), (5429,10859), (718,11489), (1969,11813), (1990,11941), (6127,12253), (3070,12281),
   (2138,12829), (6455,12911), (2153,12917), (2153,12919), (718,12923), (341,12959), (2194,13163),
   (3310,13241), (6665,13331), (6709,13417), (6710,13421), (977,13679), (6899,13799), (1790,14321),
   (7162,14323), (7282,14563), (7297,14593), (7369,14737), (2458,14747), (2459,14753), (821,14779),
   (7654,15307), (7814,15629), (2623,15737), (2623,15739), (7909,15817), (3970,15881), (662,15889),
   (2683,16097), (8159,16319), (8210,16421), (2759,16553), (310,16741), (946,17027), (8615,17231),
   (8629,17257), (8734,17467), (4510,18041), (9155,18311), (1321,18493), (3110,18661), (9455,18911),
   (9770,19541), (410,19681), (122,19763), (110,19801), (3310,19861)]

set_option maxRecDepth 20000 in
set_option maxHeartbeats 5000000 in
private theorem five_steps_checked : validFiveSteps 1 fiveSteps=true := by decide +kernel

/-- The prime divisors forced by the explicit certificate in this file. -/
def fiveForcedPrimes : Finset ℕ := (fiveSteps.map Prod.snd).toFinset

theorem fiveForcedPrimes_sound {m q : ℕ} (hf : Nat.Full 3 (pellProduct 5 (9,2) m))
    (hq : q∈fiveForcedPrimes) : q.Prime ∧ q ∣ m :=
  five_steps_sound hf fiveSteps 1 (one_dvd _) five_steps_checked q (List.mem_toFinset.mp hq)

/-- Every positive successful index in this field has at least 145 distinct prime factors. -/
theorem five_index_prime_count {m : ℕ} (hm : 0<m) (hf : Nat.Full 3 (pellProduct 5 (9,2) m)) :
    145 ≤ m.primeFactors.card := by
  let primes := (fiveSteps.map Prod.snd).toFinset
  have count : primes.card=145 := by decide +kernel
  have hs := five_steps_sound hf fiveSteps 1 (one_dvd _) five_steps_checked
  have hsub : primes ⊆ m.primeFactors := by
    intro p hp
    have := hs p (List.mem_toFinset.mp hp)
    exact Nat.mem_primeFactors.mpr ⟨this.1,this.2,hm.ne'⟩
  exact count ▸ Finset.card_le_card hsub

/-- Classical Fibonacci facts used in the large-prime obstruction. For d>30
Bilu–Hanrot–Voutier give a primitive prime. Its rank divides the usual
Frobenius index by the Fibonacci prime congruence and the rank theorem.
See Somer–Křížek, Fibonacci Quarterly 60 (2022), Theorems 2.10 and 2.11. -/
def FibonacciPrimitiveRanks : Prop :=
  ∀ d>30, ∃ p>5, p.Prime ∧ p ∣ Nat.fib d ∧ d ∣ wallIndex p ∧
    ∀ k : ℕ, p ∣ Nat.fib k → d ∣ k

/-- Each divisor d of 6m exceeding both 30 and P+1 supplies a Wall–Sun–Sun
prime of rank exactly d, where P bounds all prime factors of m. The only
additional premise is the published primitive-rank result. -/
theorem exceptional_prime_at_rank (primitive : FibonacciPrimitiveRanks) {m P d : ℕ}
    (hf : Nat.Full 3 (pellProduct 5 (9,2) m))
    (hP : ∀ q : ℕ, q.Prime → q ∣ m → q≤P) (hd : 30<d) (hsize : P+1<d) (hdm : d ∣ 6*m) :
    ∃ q>P, q.Prime ∧ q^2 ∣ Nat.fib (wallIndex q) ∧
      ∀ k : ℕ, q ∣ Nat.fib k ↔ d ∣ k := by
  obtain ⟨q,h5,hq,hqd,hde,hrank⟩ := primitive d hd
  have he : 0<wallIndex q ∧ wallIndex q≤q+1 := by unfold wallIndex; split <;> omega
  have hqP : P<q := by have := Nat.le_of_dvd he.1 hde; omega
  have hq6 : ¬q ∣ 6 := fun h =>
    (by have hle := Nat.le_of_dvd (by decide : 0<6) h
        have hne : q≠6 := fun h6 => (by subst q; exact (by decide : ¬Nat.Prime 6) hq)
        omega)
  have hout : ¬q ∣ 6*m := fun h =>
    (hq.dvd_mul.mp h).elim hq6 (fun hqm => (not_le_of_gt hqP) (hP q hq hqm))
  refine ⟨q,hqP,hq,wall_of_rank_divisor hf hq h5 (by omega) hdm hqd hout hde,?_⟩
  exact fun k => ⟨hrank k,fun h => hqd.trans (Nat.fib_dvd _ _ h)⟩

/-- Combining distinct primitive ranks with the checked index certificate, a
single pair in this field requires at least 2^144 distinct Wall–Sun–Sun primes.
The classical primitive-rank theorem is the explicit premise above. -/
theorem many_wall_primes_of_five_pair (primitive : FibonacciPrimitiveRanks) {n z : ℕ}
    (hn : 0<n) (he : n*(n+1)=5*z^2) (hl : Nat.Full 3 n) (hr : Nat.Full 3 (n+1)) :
    ∃ S : Finset ℕ, 2^144 ≤ S.card ∧
      ∀ q∈S, 5<q ∧ q.Prime ∧ q^2 ∣ Nat.fib (wallIndex q) := by
  classical
  obtain ⟨m,hm,_,_,hf⟩ := five_pair_index hn he hl hr
  let ps := m.primeFactors
  have hcount : 145 ≤ ps.card := five_index_prime_count hm hf
  have hne : ps.Nonempty := Finset.card_pos.mp (by omega)
  let P := ps.max' hne
  have hP : P∈ps := ps.max'_mem hne
  have hbound : ∀ q : ℕ, q.Prime → q ∣ m → q≤P := fun q hq hd =>
    ps.le_max' q (Nat.mem_primeFactors.mpr ⟨hq,hd,hm.ne'⟩)
  have hsub : ps ⊆ Finset.range (P+1) := fun q hq =>
    Finset.mem_range.mpr (Nat.lt_succ_of_le (ps.le_max' q hq))
  have hPsize : 144≤P := by
    have hle := Finset.card_le_card hsub
    rw [Finset.card_range] at hle
    omega
  let sets := (ps.erase P).powerset
  let idx (T : ↥sets) := 6*P*(∏ p∈T.val,p)
  have prime_in (T : ↥sets) {p : ℕ} (hp : p∈T.val) : p.Prime :=
    (Nat.mem_primeFactors.mp (Finset.mem_erase.mp (Finset.mem_powerset.mp T.property hp)).2).1
  have hchoose (T : ↥sets) : ∃ q>P, q.Prime ∧ q^2 ∣ Nat.fib (wallIndex q) ∧
      ∀ k : ℕ, q ∣ Nat.fib k ↔ idx T ∣ k := by
    have hT := Finset.mem_powerset.mp T.property
    have hPn : P∉T.val := fun h => (Finset.mem_erase.mp (hT h)).1 rfl
    have hT' : insert P T.val ⊆ ps := Finset.insert_subset hP
      (fun _ h => (Finset.mem_erase.mp (hT h)).2)
    have hdiv := (Finset.prod_dvd_prod_of_subset _ _ (fun p : ℕ => p) hT').trans (Nat.prod_primeFactors_dvd m)
    rw [Finset.prod_insert hPn] at hdiv
    have hpos : 0 < ∏ p∈T.val,p := Finset.prod_pos (fun _ h => (prime_in T h).pos)
    have hidx : 6*P ≤ idx T := by
      simpa [idx] using Nat.mul_le_mul_left (6*P) (show 1≤∏ p∈T.val,p from hpos)
    apply exceptional_prime_at_rank primitive hf hbound (by omega) (by omega)
    simpa [idx,Nat.mul_assoc] using Nat.mul_dvd_mul_left 6 hdiv
  choose f hbig hprime hwall hrank using hchoose
  have hinj : Function.Injective f := by
    intro T V heq
    have hdiv (A B : ↥sets) (h : f A=f B) : idx A ∣ idx B :=
      (hrank A _).mp (h ▸ (hrank B _).mpr (dvd_refl _))
    have hi := Nat.dvd_antisymm (hdiv _ _ heq) (hdiv _ _ heq.symm)
    have hp := Nat.eq_of_mul_eq_mul_left (show 0<6*P by omega) hi
    apply Subtype.ext
    simpa [Nat.primeFactors_prod (fun p h => prime_in T h),
      Nat.primeFactors_prod (fun p h => prime_in V h)] using congrArg Nat.primeFactors hp
  refine ⟨sets.attach.image f,?_,?_⟩
  · rw [Finset.card_image_of_injective _ hinj,Finset.card_attach,Finset.card_powerset,
      Finset.card_erase_of_mem hP]
    exact Nat.pow_le_pow_right (by decide) (by omega)
  · intro q hq
    obtain ⟨T,_,rfl⟩ := Finset.mem_image.mp hq
    have := hbig T
    exact ⟨by omega,hprime T,hwall T⟩

end Erdos366Pell

#print axioms Erdos366Pell.large_pair_or_non_wall
#print axioms Erdos366Pell.non_wall_primes_of_no_consecutive
#print axioms Erdos366Pell.unbounded_pairs_of_bounded_non_wall
#print axioms Erdos366Pell.five_index_prime_count
#print axioms Erdos366Pell.five_pair_index
#print axioms Erdos366Pell.wall_of_rank_divisor
#print axioms Erdos366Pell.exceptional_prime_at_rank
#print axioms Erdos366Pell.many_wall_primes_of_five_pair
