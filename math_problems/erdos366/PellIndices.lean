import Mathlib.Algebra.QuadraticAlgebra.Basic
import Mathlib.Algebra.CharP.Lemmas
import Mathlib.Algebra.CharP.Algebra
import Mathlib.Data.Nat.Squarefree
import Mathlib.Data.Nat.Factorial.Basic
import FormalConjecturesForMathlib.Data.Nat.Full
import Mathlib.Algebra.Field.ZMod
import Mathlib.Tactic.Linarith
import Mathlib.NumberTheory.Pell
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
# Consecutive cubefull integers and Pell indices

`consecutive_iff_squarefree_pell` gives an equivalent formulation of the
positive existence question in Erdős 366. Write `n*(n+1) = D*z^2` with `D`
squarefree. Then `(2*n+1,z)` solves Pell's equation of radicand `4*D` and is
a power of its fundamental positive solution. Dividing the index by one
copy of a repeated prime preserves cubefullness. The least successful index,
if it exists, divides every successful index for the same fundamental unit.

`two_kernel_bound` gives a finite exclusion when `D = 2`. Its proof uses
the equivalent coordinates `(2*n+1,2*z)` with radicand `2`, whose fundamental
unit is `3+2√2`. The numerical checker uses this latter convention with `D`
general and the least norm-one unit whose second coordinate is even.

`consecutive_iff_forced_pell` permits searching from index `1` by multiplying
by a prime of insufficient multiplicity in the current product. For squarefree
`D` immediately below squares, `below_square_bound` gives a uniform lower bound
and `below_square_upper_is_square` identifies the upper endpoint.
-/

namespace Erdos366Pell

def mul {R : Type*} [CommSemiring R] (D : R) (x y : R × R) : R × R :=
  (x.1*y.1+D*x.2*y.2, x.1*y.2+x.2*y.1)

/-- The two coefficients of `(t.1 + t.2 * √D)^k`. -/
def coeff {R : Type*} [CommSemiring R] (D : R) (t : R × R) : ℕ → R × R
  | 0 => (1,0)
  | k+1 => mul D (coeff D t k) t

private theorem assoc {R : Type*} [CommSemiring R] (D : R) (x y z : R × R) :
    mul D (mul D x y) z = mul D x (mul D y z) := by
  apply Prod.ext <;> simp [mul] <;> ring

theorem coeff_add {R : Type*} [CommSemiring R] (D : R) (t : R × R) (a b : ℕ) :
    coeff D t (a+b) = mul D (coeff D t a) (coeff D t b) := by
  induction b with
  | zero => simp [coeff, mul]
  | succ b ih => rw [Nat.add_succ, coeff, ih, assoc, ← coeff]

theorem coeff_mul {R : Type*} [CommSemiring R] (D : R) (t : R × R) (a b : ℕ) :
    coeff D t (a*b) = coeff D (coeff D t a) b := by
  induction b with
  | zero => simp [coeff]
  | succ b ih => rw [Nat.mul_succ, coeff_add, ih, coeff]

private theorem scale (D u v p k : ℕ) :
    coeff D (u,p*v) k =
    ((coeff (D*p^2) (u,v) k).1, p*(coeff (D*p^2) (u,v) k).2) := by
  induction k with
  | zero => simp [coeff]
  | succ k ih =>
    rw [coeff, ih, coeff]
    apply Prod.ext <;> simp [mul] <;> ring

private theorem cast_coeff (D : ℕ) (t : ℕ × ℕ) (k q : ℕ) :
    (((coeff D t k).1 : ZMod q), ((coeff D t k).2 : ZMod q)) =
    coeff (D : ZMod q) ((t.1 : ZMod q), (t.2 : ZMod q)) k := by
  induction k with
  | zero => simp [coeff]
  | succ k ih =>
    rw [coeff, coeff]
    simp only [mul, Nat.cast_add, Nat.cast_mul]
    rw [← congrArg Prod.fst ih, ← congrArg Prod.snd ih]

private theorem nilpotent_coeff {R : Type*} [CommSemiring R] (u v : R) (k : ℕ) :
    coeff 0 (u,v) (k+1) = (u^(k+1), (k+1 : ℕ)*u^k*v) := by
  induction k with
  | zero => simp [coeff, mul]
  | succ k ih =>
    rw [coeff, ih]
    apply Prod.ext
    · simp [mul, pow_succ]
    · simp [mul, pow_succ, Nat.cast_add]
      ring

theorem full_mul {a b k : ℕ} (ha : 0<a) (hb : 0<b) (hl : k.Full a) (hr : k.Full b) :
    k.Full (a*b) := by
  intro p hm
  obtain ⟨pp, hd, _⟩ := Nat.mem_primeFactors.mp hm
  rcases pp.dvd_mul.mp hd with h | h
  · exact dvd_mul_of_dvd_left (hl p (Nat.mem_primeFactors.mpr ⟨pp,h,ha.ne'⟩)) _
  · exact dvd_mul_of_dvd_right (hr p (Nat.mem_primeFactors.mpr ⟨pp,h,hb.ne'⟩)) _

theorem square_divisor {D z p : ℕ} (hz : 0<z) (hD : 0<D) (hp : p.Prime)
    (hpd : ¬p ∣ D) (hd : p ∣ z) (hf : Nat.Full 3 (D*z^2)) : p^2 ∣ z := by
  obtain ⟨q,rfl⟩ := hd
  have hprod : p ∣ D*(p*q)^2 := dvd_mul_of_dvd_right
    ((dvd_mul_right p q).trans (dvd_pow_self _ (by decide : 2 ≠ 0))) D
  have hz' : D*(p*q)^2 ≠ 0 := Nat.ne_of_gt (Nat.mul_pos hD (pow_pos hz 2))
  have hp3 := hf p (Nat.mem_primeFactors.mpr ⟨hp,hprod,hz'⟩)
  have hrew : p^2*p ∣ p^2*(D*q^2) := by
    convert hp3 using 1 <;> ring
  have hdq : p ∣ D*q^2 := Nat.dvd_of_mul_dvd_mul_left (pow_pos hp.pos 2) hrew
  have hq := hp.dvd_of_dvd_pow ((hp.dvd_mul.mp hdq).resolve_left hpd)
  simpa [pow_two] using (Nat.mul_dvd_mul_left p hq)

/-- If `g` divides a successful index and an odd unramified prime divides the
second coefficient at `g` exactly once, the successful index is divisible by `g*p`. -/
theorem force_prime {D g m n z p u v : ℕ} (t : ℕ × ℕ)
    (hn : 0<n) (hD : 0<D) (hz : 0<z) (he : n*(n+1)=D*z^2)
    (hl : Nat.Full 3 n) (hr : Nat.Full 3 (n+1))
    (hy : (coeff D t m).2=2*z) (hg : g ∣ m) (hbase : coeff D t g=(u,p*v))
    (hp : p.Prime) (hp2 : p ≠ 2) (hpd : ¬p ∣ D) (hpu : ¬p ∣ u) (hpv : ¬p ∣ v) :
    g*p ∣ m := by
  obtain ⟨k,rfl⟩ := hg
  rw [coeff_mul, hbase, scale] at hy
  change p*(coeff (D*p^2) (u,v) k).2=2*z at hy
  have hdiv : p ∣ 2*z := hy ▸ Nat.dvd_mul_right p _
  have hnot2 : ¬p ∣ 2 := fun h => hp2 ((Nat.prime_dvd_prime_iff_eq hp Nat.prime_two).mp h)
  have hsq := square_divisor hz hD hp hpd ((hp.dvd_mul.mp hdiv).resolve_left hnot2)
    (he ▸ full_mul hn (by omega) hl hr)
  have hprod : p*p ∣ p*(coeff (D*p^2) (u,v) k).2 := by
    rw [hy, ← sq]
    exact dvd_mul_of_dvd_right hsq 2
  have hd := Nat.dvd_of_mul_dvd_mul_left hp.pos hprod
  cases k with
  | zero => simp
  | succ k =>
    have hc := congrArg Prod.snd (cast_coeff (D*p^2) (u,v) (k+1) p)
    have hzero : ((coeff (D*p^2) (u,v) (k+1)).2 : ZMod p) = 0 :=
      (ZMod.natCast_eq_zero_iff _ _).mpr hd
    have : Fact (Nat.Prime p) := ⟨hp⟩
    simp only [Nat.cast_mul, Nat.cast_pow, ZMod.natCast_self, zero_pow (by decide : 2 ≠ 0),
      mul_zero, nilpotent_coeff] at hc
    have hu : (u : ZMod p) ≠ 0 := fun h => hpu ((ZMod.natCast_eq_zero_iff _ _).mp h)
    have hv : (v : ZMod p) ≠ 0 := fun h => hpv ((ZMod.natCast_eq_zero_iff _ _).mp h)
    have hm : ((k+1 : ℕ) : ZMod p) = 0 := by
      have hh := hc.symm.trans hzero
      exact (mul_eq_zero.mp ((mul_eq_zero.mp hh).resolve_right hv)).resolve_right (pow_ne_zero k hu)
    exact Nat.mul_dvd_mul_left g ((ZMod.natCast_eq_zero_iff _ _).mp hm)

theorem nat_pell_coords {d a b : ℕ} (u : Pell.Solution₁ (d : ℤ))
    (ha : u.x=(a : ℤ)) (hb : u.y=(b : ℤ)) (m : ℕ) :
    (u^m).x = ((coeff d (a,b) m).1 : ℕ) ∧ (u^m).y = ((coeff d (a,b) m).2 : ℕ) := by
  induction m with
  | zero => simp [coeff]
  | succ k ih =>
    simp only [pow_succ, Pell.Solution₁.x_mul, Pell.Solution₁.y_mul, ih.1, ih.2,
      ha, hb, coeff, mul, Nat.cast_add, Nat.cast_mul]
    exact ⟨by ring,trivial⟩

theorem x_ge_power (d a b m : ℕ) : a^m ≤ (coeff d (a,b) m).1 := by
  induction m with
  | zero => simp [coeff]
  | succ m ih =>
    rw [pow_succ,coeff]
    exact (Nat.mul_le_mul_right a ih).trans (Nat.le_add_right _ _)

private def alpha : Pell.Solution₁ 2 := Pell.Solution₁.mk 3 2 (by decide)

private theorem fundamental : Pell.IsFundamental alpha := by
  refine ⟨by decide, by decide, ?_⟩
  intro b hb
  change 3 ≤ b.x
  by_contra! h
  have h2 : b.x = 2 := by omega
  have he := b.prop
  rw [h2] at he
  norm_num at he
  omega

private theorem even_index {n z m : ℕ} (hn : 0<n) (he : n*(n+1)=2*z^2)
    (hl : Nat.Full 3 n) (hr : Nat.Full 3 (n+1)) (hy : (coeff 2 (3,2) m).2=2*z) : 2 ∣ m := by
  have hf := he ▸ full_mul hn (by omega) hl hr
  have hepos : 0<2*z^2 := he ▸ Nat.mul_pos hn (by omega)
  have h8 := hf 2 (Nat.mem_primeFactors.mpr ⟨Nat.prime_two, Nat.dvd_mul_right 2 _, hepos.ne'⟩)
  have h4 : 4 ∣ z^2 := Nat.dvd_of_mul_dvd_mul_left (by decide : 0<2) h8
  have hz : 2 ∣ z := Nat.prime_two.dvd_of_dvd_pow ((by decide : 2 ∣ 4).trans h4)
  have hscale := congrArg Prod.snd (scale 2 3 1 2 m)
  change (coeff 2 (3,2) m).2=2*(coeff 8 (3,1) m).2 at hscale
  have hzy : (coeff 8 (3,1) m).2=z := by omega
  have hc := congrArg Prod.snd (cast_coeff 8 (3,1) m 2)
  cases m with
  | zero => simp
  | succ k =>
    simp only [Nat.cast_ofNat, Nat.cast_one] at hc
    rw [show (8 : ZMod 2) = 0 by decide, show (3 : ZMod 2) = 1 by decide, nilpotent_coeff] at hc
    apply (ZMod.natCast_eq_zero_iff _ _).mp
    simpa [hzy, (ZMod.natCast_eq_zero_iff _ _).mpr hz] using hc.symm

private def Step (L g p : ℕ) : Prop :=
  g ∣ L ∧ p.Prime ∧ p ≠ 2 ∧ L.Coprime p ∧ ¬p ∣ (coeff 2 (3,2) g).1 ∧
    p ∣ (coeff 2 (3,2) g).2 ∧ ¬p^2 ∣ (coeff 2 (3,2) g).2

private instance (L g p : ℕ) : Decidable (Step L g p) := by unfold Step; infer_instance

private theorem grow {n z m L g p : ℕ} (hn : 0<n) (hz : 0<z) (he : n*(n+1)=2*z^2)
    (hl : Nat.Full 3 n) (hr : Nat.Full 3 (n+1)) (hy : (coeff 2 (3,2) m).2=2*z)
    (s : Step L g p) (hL : L ∣ m) : L*p ∣ m := by
  obtain ⟨hg,hp,hodd,hcop,hx,⟨v,hv⟩,hvv⟩ := s
  have hpv : ¬p ∣ v := by
    intro h
    exact hvv (hv ▸ (by simpa [pow_two] using Nat.mul_dvd_mul_left p h))
  have hbase : coeff 2 (3,2) g=((coeff 2 (3,2) g).1,p*v) := Prod.ext rfl hv
  have hpd : ¬p ∣ 2 := fun h => hodd ((Nat.prime_dvd_prime_iff_eq hp Nat.prime_two).mp h)
  have h := force_prime (3,2) hn (by decide) hz he hl hr hy (hg.trans hL) hbase hp hodd hpd hx hpv
  exact hcop.mul_dvd_of_dvd_of_dvd hL ((Nat.dvd_mul_left p g).trans h)

/-- A cubefull pair with squarefree part `2` in its product must start above this bound. -/
theorem two_kernel_bound {n z : ℕ} (hn : 0<n) (he : n*(n+1)=2*z^2)
    (hl : Nat.Full 3 n) (hr : Nat.Full 3 (n+1)) : 10^1000000 < n := by
  have hz : 0<z := by by_contra! h; interval_cases z; simp_all
  have hcast : (n : ℤ)*((n : ℤ)+1)=2*(z : ℤ)^2 := by exact_mod_cast he
  let point : Pell.Solution₁ 2 := Pell.Solution₁.mk (2*(n : ℤ)+1) (2*(z : ℤ)) (by nlinarith [hcast])
  obtain ⟨m,hm⟩ := fundamental.eq_pow_of_nonneg (a := point)
    (show 0<2*(n : ℤ)+1 by omega) (show 0≤2*(z : ℤ) by omega)
  have coords := nat_pell_coords (d := 2) (a := 3) (b := 2) alpha rfl rfl m
  have hx' := (congrArg Pell.Solution₁.x hm).trans coords.1
  have hy' := (congrArg Pell.Solution₁.y hm).trans coords.2
  change 2*(n : ℤ)+1 = _ at hx'
  change 2*(z : ℤ) = _ at hy'
  have hx : (coeff 2 (3,2) m).1=2*n+1 := by exact_mod_cast hx'.symm
  have hy : (coeff 2 (3,2) m).2=2*z := by exact_mod_cast hy'.symm
  have hmpos : 0<m := by by_contra! h; interval_cases m; simp [coeff] at hy; omega
  have grow' := fun {L g p} => @grow n z m L g p hn hz he hl hr hy
  have h2 := even_index hn he hl hr hy
  have h6 := grow' (by decide +kernel : Step 2 2 3) h2
  have h30 := grow' (by decide +kernel : Step 6 3 5) h6
  have h210 := grow' (by decide +kernel : Step 30 3 7) h30
  have h2310 := grow' (by decide +kernel : Step 210 6 11) h210
  have h43890 := grow' (by decide +kernel : Step 2310 10 19) h2310
  have h1009470 := grow' (by decide +kernel : Step 43890 11 23) h43890
  have hFinal := grow' (by decide +kernel : Step 1009470 15 29) h1009470
  have hsize : 29274630 ≤ m := Nat.le_of_dvd hmpos hFinal
  have hend : 3^m ≤ 2*n+1 := hx ▸ x_ge_power 2 3 2 m
  have haux (t : ℕ) (ht : 0<t) (hindex : 4*t+1 ≤ m) : 10^t<n := by
    have h1 : (10:ℕ)^t ≤ (3^4)^t := Nat.pow_le_pow_left (by decide) _
    rw [← pow_mul] at h1
    have h2 : (3:ℕ)^(4*t+1) ≤ 3^m := Nat.pow_le_pow_right (by decide) hindex
    rw [pow_succ] at h2
    have hpos : 1 < (10:ℕ)^t := one_lt_pow₀ (by decide) ht.ne'
    omega
  exact haux 1000000 (by decide) (by omega)

/-- Here the coordinates use `√(4*D)`, so the imaginary part is `z` directly. -/
def pellProduct (D : ℕ) (t : ℕ × ℕ) (k : ℕ) : ℕ := D * (coeff (4*D) t k).2^2

private theorem coeff_norm {d a b : ℕ} (hab : a^2=1+d*b^2) (k : ℕ) :
    (coeff d (a,b) k).1^2 = 1+d*(coeff d (a,b) k).2^2 := by
  induction k with
  | zero => simp [coeff]
  | succ k ih =>
    let u := (coeff d (a,b) k).1
    let v := (coeff d (a,b) k).2
    change u^2=1+d*v^2 at ih
    change (u*a+d*v*b)^2=1+d*(u*b+v*a)^2
    calc
      _ = u^2*a^2 + 2*d*u*v*a*b + d^2*v^2*b^2 := by ring
      _ = 1+d*(u^2*b^2+2*u*v*a*b+v^2*a^2) := by rw [ih, hab]; ring
      _ = _ := by ring

private def multiplier (d u v k : ℕ) := (coeff (d*v^2) (u,1) k).2

private theorem power_y (d u v k : ℕ) :
    (coeff d (u,v) k).2 = v * multiplier d u v k := by
  simpa [multiplier] using congrArg Prod.snd (scale d u 1 v k)

private theorem multiplier_dvd_iff {q d u v k : ℕ} (hq : q.Prime)
    (hd : q ∣ d*v^2) (hu : ¬q ∣ u) : q ∣ multiplier d u v k ↔ q ∣ k := by
  have : Fact q.Prime := ⟨hq⟩
  cases k with
  | zero => simp [multiplier, coeff]
  | succ k =>
    have hcast := congrArg Prod.snd (cast_coeff (d*v^2) (u,1) (k+1) q)
    have hd' : ((d*v^2 : ℕ) : ZMod q)=0 := (ZMod.natCast_eq_zero_iff _ _).mpr hd
    have hu' : (u : ZMod q)≠0 := fun h => hu ((ZMod.natCast_eq_zero_iff _ _).mp h)
    simp only [hd', nilpotent_coeff, Nat.cast_one, mul_one] at hcast
    rw [← ZMod.natCast_eq_zero_iff, ← ZMod.natCast_eq_zero_iff]
    unfold multiplier
    rw [hcast]
    simp [hu']

private theorem norm_unit_at {q d u v : ℕ} (hq : q.Prime) (hnorm : u^2=1+d*v^2)
    (hd : q ∣ d*v^2) : ¬q ∣ u := by
  intro h
  have hu : q ∣ u^2 := h.trans (dvd_pow_self _ (by decide : 2 ≠ 0))
  rw [hnorm] at hu
  have := (Nat.dvd_add_iff_left hd).mpr hu
  exact hq.not_dvd_one this

private theorem coeff_quad {R : Type*} [CommRing R] (d u v : R) (k : ℕ) :
    let z : QuadraticAlgebra R d 0 := ⟨u,v⟩
    ((z^k).re,(z^k).im)=coeff d (u,v) k := by
  dsimp only
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [pow_succ, coeff, ← ih]
    apply Prod.ext <;> simp [mul, QuadraticAlgebra.re_mul, QuadraticAlgebra.im_mul]

/-- At an odd unramified prime, raising a quadratic element to the p-th
power in characteristic p cannot turn a nonzero imaginary part into zero. -/
private theorem frobenius_y {p d u v : ℕ} (hp : p.Prime) (ho : p≠2) (hd : ¬p∣d)
    (hy : p ∣ (coeff d (u,v) p).2) : p ∣ v := by
  have : Fact p.Prime := ⟨hp⟩
  let Q := QuadraticAlgebra (ZMod p) (d : ZMod p) 0
  let f := algebraMap (ZMod p) Q
  let w : Q := QuadraticAlgebra.omega
  have : CharP Q p := charP_of_injective_algebraMap QuadraticAlgebra.algebraMap_injective p
  obtain ⟨j,hj⟩ := hp.odd_of_ne_two ho
  have hw : w^2=f (d : ZMod p) := by
    change QuadraticAlgebra.omega^2=algebraMap (ZMod p) (QuadraticAlgebra (ZMod p) (d : ZMod p) 0) (d : ZMod p)
    rw [pow_two, QuadraticAlgebra.omega_mul_omega_eq_algebraMap]; simp
  have hwp : w^p=f ((d : ZMod p)^j)*w := calc
    _ = w^(2*j+1) := congrArg (fun k : ℕ => w^k) hj
    _ = _ := by rw [pow_succ, pow_mul, hw, map_pow]
  have he : (⟨(u : ZMod p), (v : ZMod p)⟩ : Q) = f (u : ZMod p)+f (v : ZMod p)*w := by
    rw [QuadraticAlgebra.mk_eq_add_smul_omega, Algebra.smul_def]
  have hpow : ((⟨(u : ZMod p),(v : ZMod p)⟩ : Q)^p).im = (v : ZMod p)^p*(d : ZMod p)^j := by
    rw [he, add_pow_char, mul_pow, hwp, ← map_pow, ← map_pow, ← mul_assoc, ← map_mul]
    simp only [f, w, Q, QuadraticAlgebra.im_add, QuadraticAlgebra.im_mul,
      QuadraticAlgebra.algebraMap_im, QuadraticAlgebra.algebraMap_re,
      QuadraticAlgebra.omega_re, QuadraticAlgebra.omega_im, mul_zero,
      mul_one, add_zero, zero_add]
  have hzero := (ZMod.natCast_eq_zero_iff _ _).mpr hy
  have hc := congrArg Prod.snd (cast_coeff d (u,v) p p)
  have hq := congrArg Prod.snd (coeff_quad (d : ZMod p) (u : ZMod p) (v : ZMod p) p)
  have hh := hpow.symm.trans (hq.trans (hc.symm.trans hzero))
  have hd' : (d : ZMod p) ≠ 0 := fun h => hd ((ZMod.natCast_eq_zero_iff _ _).mp h)
  apply (ZMod.natCast_eq_zero_iff _ _).mp
  by_contra hv
  exact (mul_ne_zero (pow_ne_zero p hv) (pow_ne_zero j hd')) hh

private theorem even_from_norm {D a b : ℕ} (h : a^2=1+4*D*b^2) : 2∣D ∨ 2∣b := by
  have test : ∀ x d y : ZMod 8, x^2=1+4*d*y^2 → d.val%2=0 ∨ y.val%2=0 := by decide +kernel
  have hh := congrArg (fun n : ℕ => (n : ZMod 8)) h
  push_cast at hh
  have ltst := test a D b hh
  simpa [Nat.dvd_iff_mod_eq_zero, ZMod.val_natCast, Nat.mod_mod_of_dvd _ (by decide : 2 ∣ 8)] using ltst

/-- At an index divisible by a prime, that prime cannot occur to exponent
one or two in the Pell product. -/
theorem prime_in_index_full {D a b k p : ℕ} (hab : a^2=1+4*D*b^2) (hp : p.Prime)
    (hdiv : p ∣ pellProduct D (a,b) (k*p)) : p^3 ∣ pellProduct D (a,b) (k*p) := by
  let d := 4*D
  let t := coeff d (a,b) k
  let s := coeff d (a,b) (k*p)
  have ht : t.1^2=1+d*t.2^2 := coeff_norm hab k
  have hsdef : s=coeff d t p := coeff_mul d (a,b) k p
  have hsy : s.2=t.2*multiplier d t.1 t.2 p := by rw [hsdef]; exact power_y d t.1 t.2 p
  have hstep (hdiv : p ∣ d*t.2^2) : p ∣ multiplier d t.1 t.2 p :=
    (multiplier_dvd_iff hp hdiv (norm_unit_at hp ht hdiv)).mpr (dvd_refl p)
  change p ∣ D*s.2^2 at hdiv
  change p^3 ∣ D*s.2^2
  by_cases hpd : p ∣ D
  · have hpd' : p ∣ d := dvd_mul_of_dvd_right hpd 4
    have hm := hstep (dvd_mul_of_dvd_left hpd' _)
    have hps : p ∣ s.2 := hsy ▸ dvd_mul_of_dvd_right hm _
    simpa [pow_succ, Nat.mul_assoc] using Nat.mul_dvd_mul hpd (pow_dvd_pow_of_dvd hps 2)
  · have hps := hp.dvd_of_dvd_pow ((hp.dvd_mul.mp hdiv).resolve_left hpd)
    have hpt : p ∣ t.2 := by
      by_cases h2 : p=2
      · exact h2 ▸ (even_from_norm ht).resolve_left (h2 ▸ hpd)
      · have hp4 : ¬p ∣ 4 := by
          intro hh
          have := hp.dvd_of_dvd_pow (show p ∣ 2^2 from hh)
          exact h2 ((Nat.prime_dvd_prime_iff_eq hp Nat.prime_two).mp this)
        have hpd' : ¬p ∣ d := fun hh => (hp.dvd_mul.mp hh).elim hp4 hpd
        exact frobenius_y hp h2 hpd' (hsdef ▸ hps)
    have hm := hstep (dvd_mul_of_dvd_right (hpt.trans (dvd_pow_self _ (by decide : 2 ≠ 0))) d)
    have hpsq : p^2 ∣ s.2 := hsy ▸ (by simpa [sq] using Nat.mul_dvd_mul hpt hm)
    have hcube : p^3 ∣ s.2^2 := by
      simpa [pow_succ, Nat.mul_assoc] using (Nat.mul_dvd_mul hpsq hps)
    exact dvd_mul_of_dvd_right hcube D

/-- Removing a repeated prime from a Pell index preserves cubefullness. -/
theorem remove_repeated_prime {D a b p k : ℕ} (hab : a^2=1+4*D*b^2) (hp : p.Prime)
    (hf : Nat.Full 3 (pellProduct D (a,b) ((k*p)*p))) : Nat.Full 3 (pellProduct D (a,b) (k*p)) := by
  let d := 4*D
  let s := coeff d (a,b) (k*p)
  let M := multiplier d s.1 s.2 p
  have hs : s.1^2=1+d*s.2^2 := coeff_norm hab (k*p)
  have hr : (coeff d (a,b) ((k*p)*p)).2 = s.2*M := by
    rw [coeff_mul d (a,b) (k*p) p]; exact power_y d s.1 s.2 p
  have hnext : pellProduct D (a,b) ((k*p)*p)=D*s.2^2*M^2 := by
    change D*(coeff d (a,b) ((k*p)*p)).2^2=_
    rw [hr]; ring
  rw [hnext] at hf
  intro q hq
  obtain ⟨hqprime, hqdiv, hnz⟩ := Nat.mem_primeFactors.mp hq
  change q ∣ D*s.2^2 at hqdiv
  change D*s.2^2≠0 at hnz
  change q^3 ∣ D*s.2^2
  by_cases heq : q=p
  · subst q
    exact prime_in_index_full hab hp hqdiv
  · have hqd : q ∣ d*s.2^2 := by simpa [d, Nat.mul_assoc] using dvd_mul_of_dvd_right hqdiv 4
    have hnot : ¬q ∣ M := fun hh => heq ((Nat.prime_dvd_prime_iff_eq hqprime hp).mp
      ((multiplier_dvd_iff hqprime hqd (norm_unit_at hqprime hs hqd)).mp hh))
    have hcop := ((hqprime.coprime_iff_not_dvd.mpr hnot).pow_left 3).pow_right 2
    have hmpos : M≠0 := fun h => hnot (h ▸ dvd_zero q)
    have hqnext := hf q (Nat.mem_primeFactors.mpr ⟨hqprime,dvd_mul_of_dvd_left hqdiv _,
      Nat.mul_ne_zero hnz (pow_ne_zero 2 hmpos)⟩)
    exact hcop.dvd_of_dvd_mul_right hqnext

/-- For any positive successful index, its squarefree radical is also successful. -/
theorem full_at_radical {D a b m : ℕ} (hab : a^2=1+4*D*b^2) (hm : 0<m)
    (hf : Nat.Full 3 (pellProduct D (a,b) m)) :
    Nat.Full 3 (pellProduct D (a,b) (∏ p ∈ m.primeFactors, p)) := by
  induction m using Nat.strong_induction_on with
  | h m ih =>
    by_cases hs : Squarefree m
    · simpa [Nat.prod_primeFactors_of_squarefree hs] using hf
    · rw [Nat.squarefree_iff_prime_squarefree] at hs
      push Not at hs
      obtain ⟨p,hp,k,hk⟩ := hs
      have he : m=(k*p)*p := by rw [hk]; ring
      have hkpos : 0<k*p := by
        by_contra! h
        have hl : k*p=0 := by omega
        simp [he, hl] at hm
      have hlt : k*p<m := he ▸ (show k*p<k*p*p from by nlinarith [hp.one_lt])
      have hsmall : Nat.Full 3 (pellProduct D (a,b) (k*p)) := remove_repeated_prime hab hp (he ▸ hf)
      have hset : m.primeFactors=(k*p).primeFactors := calc
        _ = (k*p).primeFactors ∪ p.primeFactors := he ▸ Nat.primeFactors_mul hkpos.ne' hp.ne_zero
        _ = _ := Finset.union_eq_left.mpr (Nat.primeFactors_mono (Nat.dvd_mul_left p k) hkpos.ne')
      rw [hset]
      exact ih (k*p) hlt hkpos hsmall

private theorem nat_pell_norm {D : ℕ} {u : Pell.Solution₁ ((4*D : ℕ) : ℤ)}
    (hu : Pell.IsFundamental u) : u.x.toNat^2=1+4*D*u.y.toNat^2 := by
  have hx := Int.toNat_of_nonneg hu.x_pos.le
  have hy := Int.toNat_of_nonneg hu.2.1.le
  have h := u.prop_x
  rw [← hx, ← hy] at h
  exact_mod_cast h

private theorem full_factor {n m k : ℕ} (hm : m≠0) (hc : n.Coprime m)
    (h : Nat.Full k (n*m)) : Nat.Full k n := by
  intro p hp
  obtain ⟨pp,hd,hn⟩ := Nat.mem_primeFactors.mp hp
  have hpk := h p (Nat.mem_primeFactors.mpr ⟨pp,dvd_mul_of_dvd_left hd _,Nat.mul_ne_zero hn hm⟩)
  exact ((hc.of_dvd_left hd).pow_left k).dvd_of_dvd_mul_right hpk

private theorem squarefree_radical (m : ℕ) : Squarefree (∏ p ∈ m.primeFactors, p) := by
  refine Finset.squarefree_prod_of_pairwise_isCoprime (fun p hp q hq hpq => ?_)
    (fun p hp => (Nat.mem_primeFactors.mp hp).1.squarefree)
  change IsRelPrime p q
  rw [← Nat.coprime_iff_isRelPrime]
  exact (Nat.coprime_primes (Nat.mem_primeFactors.mp hp).1 (Nat.mem_primeFactors.mp hq).1).mpr hpq

/-- A cubefull positive-index Pell product yields a consecutive pair with the given coordinates. -/
theorem pair_at_full_index {D a b m : ℕ} (hab : a^2=1+4*D*b^2) (ha : 1<a) (hm : 0<m)
    (hf : Nat.Full 3 (pellProduct D (a,b) m)) :
    ∃ n>0, (coeff (4*D) (a,b) m).1 = 2*n+1 ∧ n*(n+1)=pellProduct D (a,b) m ∧
      Nat.Full 3 n ∧ Nat.Full 3 (n+1) := by
  let x := (coeff (4*D) (a,b) m).1
  let z := (coeff (4*D) (a,b) m).2
  have he : x^2=1+4*D*z^2 := coeff_norm hab m
  have hxpos : 1<x := (one_lt_pow₀ ha hm.ne').trans_le (x_ge_power _ _ _ _)
  have hxodd : Odd x := by
    rcases Nat.even_or_odd x with ⟨j,hj⟩ | hj
    · have heq : 4*j^2=1+4*(D*z^2) := by rw [← Nat.mul_assoc 4 D]; rw [hj] at he; nlinarith [he]
      omega
    · exact hj
  obtain ⟨n,hn⟩ := hxodd
  have hnpos : 0<n := by omega
  have hprod : n*(n+1)=D*z^2 := by rw [hn] at he; nlinarith [he]
  change Nat.Full 3 (D*z^2) at hf
  rw [←hprod] at hf
  have hcop : n.Coprime (n+1) := by simp
  exact ⟨n,hnpos,hn,hprod,full_factor (Nat.succ_ne_zero n) hcop hf,
    full_factor hnpos.ne' hcop.symm (Nat.mul_comm n (n+1) ▸ hf)⟩

/-- A witness for the original problem can be sought at squarefree indices of
fundamental Pell solutions. The squarefree number `D` refers to the product. -/
def squarefreePellWitness : Prop :=
  ∃ (D : ℕ) (u : Pell.Solution₁ ((4*D : ℕ) : ℤ)) (m : ℕ),
    1<D ∧ Squarefree D ∧ Pell.IsFundamental u ∧ 0<m ∧ Squarefree m ∧
    Nat.Full 3 (pellProduct D (u.x.toNat,u.y.toNat) m)

/-- The left-hand side is the exact positive existence statement in the upstream file. -/
theorem consecutive_iff_squarefree_pell :
    (∃ n > 0, (3).Full n ∧ (3).Full (n + 1)) ↔ squarefreePellWitness := by
  constructor
  · rintro ⟨n,hn,hl,hr⟩
    obtain ⟨D,z,hD,hz,he,hDs⟩ := Nat.sq_mul_squarefree_of_pos (Nat.mul_pos hn (Nat.succ_pos n))
    have hcast : (z : ℤ)^2*(D : ℤ)=(n : ℤ)*((n : ℤ)+1) := by exact_mod_cast he
    let point : Pell.Solution₁ ((4*D : ℕ) : ℤ) :=
      Pell.Solution₁.mk (2*(n : ℤ)+1) z (by push_cast; nlinarith [hcast])
    have hpx : 1<point.x := show 1<2*(n : ℤ)+1 by omega
    have hns := Pell.Solution₁.d_nonsquare_of_one_lt_x hpx
    have hD' : 1<D := by
      by_contra! h
      have h1 : D=1 := by omega
      exact hns ⟨2, by simp [h1]⟩
    obtain ⟨u,hu⟩ := Pell.IsFundamental.exists_of_not_isSquare (by exact_mod_cast Nat.mul_pos (by decide : 0<4) hD) hns
    obtain ⟨k,hk⟩ := hu.eq_pow_of_nonneg (a:=point) (by omega) (show 0 ≤ (z : ℤ) by positivity)
    have hkpos : 0<k := by
      by_contra! h
      have : k=0 := by omega
      simp [this] at hk
      simp [hk] at hpx
    have hcoords := nat_pell_coords u (Int.toNat_of_nonneg hu.x_pos.le).symm
      (Int.toNat_of_nonneg hu.2.1.le).symm k
    have hz' := (congrArg Pell.Solution₁.y hk).trans hcoords.2
    change (z : ℤ)=_ at hz'
    have hzk : (coeff (4*D) (u.x.toNat,u.y.toNat) k).2=z := by exact_mod_cast hz'.symm
    have hf : Nat.Full 3 (pellProduct D (u.x.toNat,u.y.toNat) k) := by
      rw [pellProduct,hzk,Nat.mul_comm D,he]
      exact full_mul hn (Nat.succ_pos n) hl hr
    have hrad := squarefree_radical k
    exact ⟨D,u,_,hD',hDs,hu,Nat.pos_of_ne_zero hrad.ne_zero,hrad,full_at_radical (nat_pell_norm hu) hkpos hf⟩
  · rintro ⟨D,u,m,_,_,hu,hm,_,hf⟩
    obtain ⟨n,hn,_,_,hl,hr⟩ := pair_at_full_index (nat_pell_norm hu)
      (show 1<u.x.toNat by have := hu.1; omega) hm hf
    exact ⟨n,hn,hl,hr⟩

private theorem gcd_y_add {d a b : ℕ} (hab : a^2=1+d*b^2) (m n : ℕ) :
    Nat.gcd (coeff d (a,b) m).2 (coeff d (a,b) (n+m)).2 =
    Nat.gcd (coeff d (a,b) m).2 (coeff d (a,b) n).2 := by
  let u := coeff d (a,b) m
  let v := coeff d (a,b) n
  have hc : u.1.Coprime u.2 := by
    apply Nat.coprime_of_dvd
    intro p hp hpx hpy
    have hnd : p ∣ d*u.2^2 := dvd_mul_of_dvd_right (hpy.trans (dvd_pow_self _ (by decide : 2 ≠ 0))) d
    exact norm_unit_at hp (coeff_norm hab m) hnd hpx
  rw [coeff_add]
  change Nat.gcd u.2 (v.1*u.2+v.2*u.1)=Nat.gcd u.2 v.2
  rw [Nat.add_comm, Nat.gcd_add_mul_right_right]
  exact hc.gcd_mul_right_cancel_right _

private theorem gcd_y {d a b : ℕ} (hab : a^2=1+d*b^2) (m n : ℕ) :
    (coeff d (a,b) (Nat.gcd m n)).2=Nat.gcd (coeff d (a,b) m).2 (coeff d (a,b) n).2 := by
  let y := fun k => (coeff d (a,b) k).2
  have addmul (i j k : ℕ) : Nat.gcd (y i) (y (j+k*i))=Nat.gcd (y i) (y j) := by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [Nat.succ_mul, ← Nat.add_assoc]
      exact (gcd_y_add hab i (j+k*i)).trans ih
  change y (Nat.gcd m n)=Nat.gcd (y m) (y n)
  induction m, n using Nat.gcd.induction with
  | H0 => simp [y,coeff]
  | H1 m n _ ih =>
    rw [← Nat.gcd_rec m n] at ih
    conv_rhs => rw [← Nat.mod_add_div' n m]
    rwa [addmul, Nat.gcd_comm (y m) _]

/-- A prime occurring just once in the second coefficient cannot occur twice
at any index coprime to that prime. -/
theorem simple_prime_at_coprime_index {d a b m e p : ℕ} (hab : a^2=1+d*b^2)
    (hp : p.Prime) (hpm : p ∣ (coeff d (a,b) m).2) (hsimple : ¬p^2 ∣ (coeff d (a,b) m).2)
    (hpe : ¬p ∣ e) : ¬p^2 ∣ (coeff d (a,b) e).2 := by
  intro hsquare
  let g := m.gcd e
  let t := coeff d (a,b) g
  have hpt : p ∣ t.2 := by
    change p ∣ (coeff d (a,b) (m.gcd e)).2
    rw [gcd_y hab]
    exact Nat.dvd_gcd hpm ((dvd_pow_self p (by decide : 2 ≠ 0)).trans hsquare)
  have hd : p ∣ d*t.2^2 := dvd_mul_of_dvd_right
    (hpt.trans (dvd_pow_self _ (by decide : 2 ≠ 0))) _
  obtain ⟨j,hj⟩ := Nat.gcd_dvd_right m e
  have hnj : ¬p ∣ j := fun h => hpe (hj ▸ dvd_mul_of_dvd_right h g)
  have hM : ¬p ∣ multiplier d t.1 t.2 j := fun h =>
    hnj ((multiplier_dvd_iff hp hd (norm_unit_at hp (coeff_norm hab g) hd)).mp h)
  have hy (i : ℕ) : (coeff d (a,b) (g*i)).2=t.2*multiplier d t.1 t.2 i := by
    rw [coeff_mul]; exact power_y d t.1 t.2 i
  have hsq : p^2 ∣ t.2 := ((hp.coprime_iff_not_dvd.mpr hM).pow_left 2).dvd_of_dvd_mul_right
    (show p^2 ∣ t.2*multiplier d t.1 t.2 j by rw [← hy, ← hj]; exact hsquare)
  obtain ⟨k,hk⟩ := Nat.gcd_dvd_left m e
  apply hsimple
  conv_rhs => rw [hk,hy]
  exact dvd_mul_of_dvd_left hsq _


/-- A failed index divisible by C! exposes a prime above C, provided C
also bounds the squarefree-part parameter D. It occurs exactly once in
the second coefficient, and never twice at an index coprime to it. -/
theorem prime_above_factorial_of_failed_index {D a b C m : ℕ}
    (hab : a^2=1+4*D*b^2) (hD : 0<D) (hbound : D≤C) (hfac : C.factorial ∣ m)
    (hf : ¬Nat.Full 3 (pellProduct D (a,b) m)) :
    ∃ p>C, p.Prime ∧ ¬p ∣ m ∧ p ∣ (coeff (4*D) (a,b) m).2 ∧
      ∀ e : ℕ, ¬p ∣ e → ¬p^2 ∣ (coeff (4*D) (a,b) e).2 := by
  unfold Nat.Full at hf
  push Not at hf
  obtain ⟨p,hmem,hbad⟩ := hf
  obtain ⟨hp,hpdiv,_⟩ := Nat.mem_primeFactors.mp hmem
  have hpm : ¬p ∣ m := by
    rintro ⟨k,hk⟩
    rw [Nat.mul_comm] at hk
    rw [hk] at hpdiv hbad
    exact hbad (prime_in_index_full hab hp hpdiv)
  have hlarge : C<p := by
    by_contra! h
    exact hpm ((Nat.dvd_factorial hp.pos h).trans hfac)
  have hpD : ¬p ∣ D := fun h => (not_le_of_gt (hbound.trans_lt hlarge)) (Nat.le_of_dvd hD h)
  let y := (coeff (4*D) (a,b) m).2
  change p ∣ D*y^2 at hpdiv
  change ¬p^3 ∣ D*y^2 at hbad
  have hpy : p ∣ y := hp.dvd_of_dvd_pow ((hp.dvd_mul.mp hpdiv).resolve_left hpD)
  have hs : ¬p^2 ∣ y := by
    intro h2
    have h3 : p^3 ∣ y^2 := by simpa [pow_succ, Nat.mul_assoc] using Nat.mul_dvd_mul h2 hpy
    exact hbad (dvd_mul_of_dvd_right h3 _)
  exact ⟨p,hlarge,hp,hpm,hpy,fun _ he => simple_prime_at_coprime_index hab hp hpy hs he⟩

/-- A global disproof forces infinitely many simple prime factors separately
in every nontrivial positive Pell sequence of the displayed norm. -/
theorem no_pair_implies_unbounded_pell_primes {D a b : ℕ} (hab : a^2=1+4*D*b^2)
    (hD : 0<D) (ha : 1<a) (noPair : ¬(∃ n>0, Nat.Full 3 n ∧ Nat.Full 3 (n+1))) (B : ℕ) :
    ∃ p>B, p.Prime ∧ ∃ m>0, p ∣ (coeff (4*D) (a,b) m).2 ∧
      ¬p^2 ∣ (coeff (4*D) (a,b) m).2 ∧ ∀ e : ℕ, ¬p ∣ e → ¬p^2 ∣ (coeff (4*D) (a,b) e).2 := by
  let m := (B+D).factorial
  have hm : 0<m := Nat.factorial_pos _
  have hf : ¬Nat.Full 3 (pellProduct D (a,b) m) := by
    intro h
    obtain ⟨n,hn,_,_,hl,hr⟩ := pair_at_full_index hab ha hm h
    exact noPair ⟨n,hn,hl,hr⟩
  obtain ⟨p,hlarge,hp,hpm,hpy,hs⟩ := prime_above_factorial_of_failed_index hab hD
    (show D≤B+D by omega) (dvd_refl _) hf
  exact ⟨p,by omega,hp,m,hm,hpy,hs m hpm,hs⟩

private theorem full_gcd {u v k : ℕ} (hu : Nat.Full k u) (hv : Nat.Full k v) : Nat.Full k (u.gcd v) := by
  by_cases h0 : u=0
  · simpa [h0] using hv
  by_cases h1 : v=0
  · simpa [h1] using hu
  intro p hp
  obtain ⟨pp,hd,_⟩ := Nat.mem_primeFactors.mp hp
  exact Nat.dvd_gcd (hu p (Nat.mem_primeFactors.mpr ⟨pp,hd.trans (Nat.gcd_dvd_left _ _),h0⟩))
    (hv p (Nat.mem_primeFactors.mpr ⟨pp,hd.trans (Nat.gcd_dvd_right _ _),h1⟩))

/-- Whenever a fixed Pell sequence has positive successful indices, there is a
squarefree successful index dividing every one of them. -/
theorem least_successful_index {D a b : ℕ} (hab : a^2=1+4*D*b^2)
    (h : ∃ k>0, Nat.Full 3 (pellProduct D (a,b) k)) :
    ∃ l>0, Squarefree l ∧ Nat.Full 3 (pellProduct D (a,b) l) ∧
      ∀ m>0, Nat.Full 3 (pellProduct D (a,b) m) → l ∣ m := by
  classical
  let l := Nat.find h
  have hl : 0<l ∧ Nat.Full 3 (pellProduct D (a,b) l) := Nat.find_spec h
  have minimal {j : ℕ} (hj : 0<j) (hf : Nat.Full 3 (pellProduct D (a,b) j)) : l≤j :=
    Nat.find_min' h ⟨hj,hf⟩
  have hr := squarefree_radical l
  have hrad := full_at_radical hab hl.1 hl.2
  have he : (∏ p ∈ l.primeFactors, p)=l := le_antisymm (Nat.le_of_dvd hl.1 (Nat.prod_primeFactors_dvd l))
    (minimal (Nat.pos_of_ne_zero hr.ne_zero) hrad)
  refine ⟨l,hl.1,he ▸ hr,hl.2,?_⟩
  intro m hm hf
  have hg := full_gcd hl.2 hf
  have heq : pellProduct D (a,b) (Nat.gcd l m)=(pellProduct D (a,b) l).gcd (pellProduct D (a,b) m) := by
    simp only [pellProduct, gcd_y hab, Nat.gcd_mul_left, Nat.pow_gcd_pow]
  rw [←heq] at hg
  exact Nat.gcd_eq_left_iff_dvd.mp (le_antisymm (Nat.gcd_le_left _ hl.1) (minimal (Nat.gcd_pos_of_pos_left _ hl.1) hg))
/-- A prime with insufficient multiplicity at index `g` must divide `m/g` at
any successful multiple `m`. This includes `2` and all primes dividing `D`. -/
theorem defect_forces_index {D a b m g p : ℕ} (hab : a^2=1+4*D*b^2)
    (hp : p.Prime) (hdiv : p ∣ pellProduct D (a,b) g) (hbad : ¬p^3 ∣ pellProduct D (a,b) g)
    (hg : g ∣ m) (hf : Nat.Full 3 (pellProduct D (a,b) m)) : g*p ∣ m := by
  obtain ⟨k,rfl⟩ := hg
  let d := 4*D
  let u := coeff d (a,b) g
  let M := multiplier d u.1 u.2 k
  change p ∣ D*u.2^2 at hdiv
  change ¬p^3 ∣ D*u.2^2 at hbad
  have hn : D*u.2^2≠0 := fun h => hbad (h ▸ dvd_zero _)
  have hd : p ∣ d*u.2^2 := by simpa [d,Nat.mul_assoc] using dvd_mul_of_dvd_right hdiv 4
  have hu := norm_unit_at hp (coeff_norm hab g) hd
  have hy : (coeff d (a,b) (g*k)).2=u.2*M := by rw [coeff_mul]; exact power_y d u.1 u.2 k
  have hprod : pellProduct D (a,b) (g*k)=(D*u.2^2)*M^2 := by
    change D*(coeff d (a,b) (g*k)).2^2=_
    rw [hy]; ring
  apply Nat.mul_dvd_mul_left
  by_contra hnk
  have hM : ¬p ∣ M := fun h => hnk ((multiplier_dvd_iff hp hd hu).mp h)
  have hMpos : M≠0 := fun h => hM (h ▸ dvd_zero _)
  rw [hprod] at hf
  have hnext := hf p (Nat.mem_primeFactors.mpr ⟨hp,dvd_mul_of_dvd_left hdiv _,
    Nat.mul_ne_zero hn (pow_ne_zero 2 hMpos)⟩)
  exact hbad ((((hp.coprime_iff_not_dvd.mpr hM).pow_left 3).pow_right 2).dvd_of_dvd_mul_right hnext)

/-- Starting from `1`, adjoin a prime whose exponent in the current product is one or two. -/
inductive ForcedIndex (D : ℕ) (t : ℕ × ℕ) : ℕ → Prop where
  | one : ForcedIndex D t 1
  | step {g p : ℕ} (prev : ForcedIndex D t g) (hp : p.Prime)
      (hdiv : p ∣ pellProduct D t g) (hbad : ¬p^3 ∣ pellProduct D t g) : ForcedIndex D t (g*p)

private theorem forced_pos {D g : ℕ} {t : ℕ × ℕ} (h : ForcedIndex D t g) : 0<g := by
  induction h with
  | one => decide
  | step _ hp _ _ ih => exact Nat.mul_pos ih hp.pos

theorem forced_divides_success {D a b g m : ℕ} (hab : a^2=1+4*D*b^2)
    (h : ForcedIndex D (a,b) g) (hf : Nat.Full 3 (pellProduct D (a,b) m)) : g ∣ m := by
  induction h with
  | one => exact one_dvd _
  | step _ hp hd hbad ih => exact defect_forces_index hab hp hd hbad ih hf

/-- If there is a successful positive index, the search from any forced index
can reach one in finitely many further steps. Every such path is bounded by the witness. -/
theorem reach_success {D a b m : ℕ} (hab : a^2=1+4*D*b^2) (hm : 0<m)
    (hf : Nat.Full 3 (pellProduct D (a,b) m)) (g : ℕ) (hg : ForcedIndex D (a,b) g) :
    ∃ j, ForcedIndex D (a,b) j ∧ Nat.Full 3 (pellProduct D (a,b) j) ∧ g ∣ j := by
  by_cases hgood : Nat.Full 3 (pellProduct D (a,b) g)
  · exact ⟨g,hg,hgood,dvd_refl g⟩
  · unfold Nat.Full at hgood
    push Not at hgood
    obtain ⟨p,hpm,hbad⟩ := hgood
    obtain ⟨hp,hd,_⟩ := Nat.mem_primeFactors.mp hpm
    have hnew := ForcedIndex.step hg hp hd hbad
    have hle := Nat.le_of_dvd hm (forced_divides_success hab hnew hf)
    have hlt : g<g*p := by have := forced_pos hg; nlinarith [hp.one_lt]
    have hdec : m-g*p<m-g := by omega
    obtain ⟨j,hj,hfull,hgj⟩ := reach_success hab hm hf (g*p) hnew
    exact ⟨j,hj,hfull,(Nat.dvd_mul_right g p).trans hgj⟩
termination_by m-g

/-- The same existence question restricted to indices reached by prime forcing. -/
theorem consecutive_iff_forced_pell :
    (∃ n > 0, (3).Full n ∧ (3).Full (n + 1)) ↔
    ∃ (D : ℕ) (u : Pell.Solution₁ ((4*D : ℕ) : ℤ)) (m : ℕ),
      1<D ∧ Squarefree D ∧ Pell.IsFundamental u ∧ Squarefree m ∧
      ForcedIndex D (u.x.toNat,u.y.toNat) m ∧ Nat.Full 3 (pellProduct D (u.x.toNat,u.y.toNat) m) := by
  rw [consecutive_iff_squarefree_pell]
  constructor
  · rintro ⟨D,u,k,hD,hsD,hu,hk,hsk,hfull⟩
    have hab := nat_pell_norm hu
    obtain ⟨m,hm,hf,_⟩ := reach_success hab hk hfull 1 ForcedIndex.one
    have hdvd := forced_divides_success hab hm hfull
    exact ⟨D,u,m,hD,hsD,hu,hsk.squarefree_of_dvd hdvd,hm,hf⟩
  · rintro ⟨D,u,m,hD,hsD,hu,hsm,hm,hf⟩
    exact ⟨D,u,m,hD,hsD,hu,forced_pos hm,hsm,hf⟩

/-- Every prime of the squarefree part `D` missing from the fundamental
imaginary coefficient `b` divides the index of a successful pair. -/
theorem kernel_quotient_divides_index {D a b m : ℕ} (hs : Squarefree D) (hab : a^2=1+4*D*b^2)
    (hb : 0<b) (hm : 0<m) (hf : Nat.Full 3 (pellProduct D (a,b) m)) : D / D.gcd b ∣ m := by
  let q := D / D.gcd b
  have hq : q ∣ D := Nat.div_dvd_of_dvd (Nat.gcd_dvd_left _ _)
  have hsq : Squarefree q := hs.squarefree_of_dvd hq
  have hcop : q.Coprime b := Nat.coprime_div_gcd_of_squarefree hs hb.ne'
  change q ∣ m
  rw [← Nat.prod_primeFactors_of_squarefree hsq, Nat.prod_primeFactors_dvd_iff hm.ne']
  intro p hpm
  obtain ⟨hp,hpq,_⟩ := Nat.mem_primeFactors.mp hpm
  have hpd := hpq.trans hq
  have hpb := hp.coprime_iff_not_dvd.mp (hcop.of_dvd_left hpq)
  have hbad : ¬p^3 ∣ D*b^2 := by
    intro h
    have hd3 := (((hp.coprime_iff_not_dvd.mpr hpb).pow_left 3).pow_right 2).dvd_of_dvd_mul_right h
    exact (Nat.squarefree_iff_prime_squarefree.mp hs p hp) (by
      simpa [sq] using (show p^2 ∣ D from (pow_dvd_pow p (by decide : 2≤3)).trans hd3))
  have seed : pellProduct D (a,b) 1=D*b^2 := by simp [pellProduct,coeff,mul]
  have forced := defect_forces_index hab hp (seed ▸ dvd_mul_of_dvd_left hpd _) (seed ▸ hbad) (one_dvd m) hf
  exact Nat.mem_primeFactors.mpr ⟨hp,by simpa using forced,hm.ne'⟩

/-- For `D+1=s²`, the point `(2D+1,s)` is fundamental for radicand `4D`.
If `0<t<s`, the putative coordinate squared lies strictly between
`(2*s*t-1)^2` and `(2*s*t)^2`. -/
private theorem below_square_fundamental {D s : ℕ} (hs : 2≤s) (he : D+1=s^2) :
    ∃ u : Pell.Solution₁ ((4*D : ℕ) : ℤ), Pell.IsFundamental u ∧ u.x=((2*D+1 : ℕ) : ℤ) ∧ u.y=(s : ℤ) := by
  have hD : 0<D := by nlinarith [he,hs]
  have hZ : (D : ℤ)+1=(s : ℤ)^2 := by exact_mod_cast he
  have hd : (D : ℤ)=(s : ℤ)^2-1 := by omega
  let u : Pell.Solution₁ ((4*D : ℕ) : ℤ) := Pell.Solution₁.mk (2*(D : ℤ)+1) (s : ℤ)
    (by push_cast; rw [hd]; ring)
  refine ⟨u,⟨show 1<2*(D : ℤ)+1 by omega,show 0<(s : ℤ) by omega,?_⟩,by simp [u],rfl⟩
  intro v hv
  let t := |v.y|
  have hx : v.x^2=1+4*(D : ℤ)*t^2 := by simpa [t, sq_abs] using v.prop_x
  have ht : 0<t := by
    have := abs_nonneg v.y
    by_contra! h
    have h0 : t=0 := by change 0≤t at this; omega
    rw [h0] at hx
    nlinarith
  have hboth : 0≤2*(s : ℤ)*t-1 := by nlinarith [show (2:ℤ)≤s by exact_mod_cast hs,mul_pos (show 0<(s : ℤ) by omega) ht]
  have hst : (s : ℤ)≤t := by
    by_contra! hlt
    have hl : (2*(s : ℤ)*t-1)^2<v.x^2 := by rw [hx,hd]; nlinarith [mul_pos ht (sub_pos.mpr hlt)]
    have hr : v.x^2<(2*(s : ℤ)*t)^2 := by rw [hx,hd]; nlinarith [show 1≤t^2 by nlinarith]
    have hlow := (sq_lt_sq₀ hboth (by omega : 0≤v.x)).mp hl
    have hhigh := (sq_lt_sq₀ (by omega : 0≤v.x) (by omega : 0≤2*(s : ℤ)*t)).mp hr
    omega
  have hsq : (s : ℤ)^2≤t^2 := (sq_le_sq₀ (by positivity) ht.le).mpr hst
  change 2*(D : ℤ)+1≤v.x
  apply (sq_le_sq₀ (by positivity) (by omega)).mp
  rw [hx]
  have hbase : (2*(D : ℤ)+1)^2 = 1+4*(D : ℤ)*(s : ℤ)^2 := by rw [hd]; ring
  rw [hbase]
  gcongr

private theorem below_square_coordinates {D s n z : ℕ} (hs : 2≤s) (he : D+1=s^2)
    (hn : 0<n) (hprod : n*(n+1)=D*z^2) : ∃ m>0,
    (coeff (4*D) (2*D+1,s) m).1=2*n+1 ∧ (coeff (4*D) (2*D+1,s) m).2=z := by
  obtain ⟨u,hu,hux,huy⟩ := below_square_fundamental hs he
  have hZ : (n : ℤ)*((n : ℤ)+1)=(D : ℤ)*(z : ℤ)^2 := by exact_mod_cast hprod
  let v : Pell.Solution₁ ((4*D : ℕ) : ℤ) := Pell.Solution₁.mk (2*(n : ℤ)+1) z (by push_cast; nlinarith [hZ])
  obtain ⟨m,hm⟩ := hu.eq_pow_of_nonneg (a:=v) (show 0<2*(n : ℤ)+1 by omega) (show 0≤(z : ℤ) by positivity)
  have coords := nat_pell_coords u hux huy m
  have hx := (congrArg Pell.Solution₁.x hm).trans coords.1
  have hy := (congrArg Pell.Solution₁.y hm).trans coords.2
  change 2*(n : ℤ)+1=_ at hx
  change (z : ℤ)=_ at hy
  have hx' : (coeff (4*D) (2*D+1,s) m).1=2*n+1 := by exact_mod_cast hx.symm
  have hy' : (coeff (4*D) (2*D+1,s) m).2=z := by exact_mod_cast hy.symm
  have hpos : 0<m := by by_contra! h; interval_cases m; simp [coeff] at hx'; omega
  exact ⟨m,hpos,hx',hy'⟩

/-- In every field `D=s²-1`, the upper endpoint of any such pair is a square. -/
theorem below_square_upper_is_square {D s n z : ℕ} (hs : 2≤s) (he : D+1=s^2)
    (hn : 0<n) (hprod : n*(n+1)=D*z^2) : IsSquare (n+1) := by
  obtain ⟨m,_,hx,_⟩ := below_square_coordinates hs he hn hprod
  let t := coeff D (s,1) m
  have hnorm : t.1^2=1+D*t.2^2 := coeff_norm (by simpa [Nat.add_comm] using he.symm) m
  have hbase : coeff D (s,1) 2=(2*D+1,2*s) := by
    apply Prod.ext <;> simp [coeff,mul] <;> nlinarith [he]
  have hscale := congrArg Prod.fst (scale D (2*D+1) s 2 m)
  have hxc : (coeff (4*D) (2*D+1,s) m).1=(coeff D (s,1) (m+m)).1 := calc
    _ = (coeff D (2*D+1,2*s) m).1 := by simpa [Nat.mul_comm D] using hscale.symm
    _ = (coeff D (s,1) (2*m)).1 := by rw [coeff_mul,hbase]
    _ = _ := by rw [two_mul]
  rw [coeff_add] at hxc
  change (coeff (4*D) (2*D+1,s) m).1=t.1*t.1+D*t.2*t.2 at hxc
  exact ⟨t.1, by nlinarith [hx,hxc,hnorm]⟩

/-- A uniform height bound for the family of squarefree `D` immediately below squares. -/
theorem below_square_bound {D s n z : ℕ} (hDs : Squarefree D) (hs : 2≤s) (he : D+1=s^2)
    (hn : 0<n) (hprod : n*(n+1)=D*z^2) (hl : Nat.Full 3 n) (hr : Nat.Full 3 (n+1)) :
    (2*D+1)^D ≤ 2*n+1 := by
  obtain ⟨m,hpos,hx',hy'⟩ := below_square_coordinates hs he hn hprod
  have hnorm : (2*D+1)^2=1+4*D*s^2 := by rw [←he]; ring
  have hf : Nat.Full 3 (pellProduct D (2*D+1,s) m) := by
    rw [pellProduct,hy',←hprod]
    exact full_mul hn (Nat.succ_pos _) hl hr
  have hcop : D.Coprime s := by
    apply Nat.coprime_of_dvd
    intro p hp hpd hps
    have h2 : p ∣ D+1 := he ▸ (hps.trans (dvd_pow_self _ (by decide : 2 ≠ 0)))
    exact hp.not_dvd_one ((Nat.dvd_add_iff_right hpd).mpr h2)
  have hdiv : D ∣ m := by
    simpa [hcop.gcd_eq_one] using kernel_quotient_divides_index hDs hnorm (by omega : 0<s) hpos hf
  rw [←hx']
  exact (Nat.pow_le_pow_right (by omega : 0<2*D+1) (Nat.le_of_dvd hpos hdiv)).trans (x_ge_power _ _ _ _)

end Erdos366Pell

#print axioms Erdos366Pell.force_prime
#print axioms Erdos366Pell.two_kernel_bound
#print axioms Erdos366Pell.full_at_radical
#print axioms Erdos366Pell.least_successful_index
#print axioms Erdos366Pell.consecutive_iff_squarefree_pell
#print axioms Erdos366Pell.consecutive_iff_forced_pell
#print axioms Erdos366Pell.below_square_bound
#print axioms Erdos366Pell.below_square_upper_is_square
#print axioms Erdos366Pell.kernel_quotient_divides_index
#print axioms Erdos366Pell.no_pair_implies_unbounded_pell_primes
