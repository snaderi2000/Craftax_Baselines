import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Algebra.Order.BigOperators.GroupWithZero.Finset
import Mathlib.Data.Nat.Factorization.Basic
import FormalConjecturesForMathlib.Data.Nat.Full

/-!
# A divisor condition for two multiples of cubes at distance one

Write the smaller coefficient as A, the coefficient difference as h, the
smaller cube base as y and the base difference as d. For fixed positive
h,d, the divisors of h²d⁶+27 determine a finite list containing every
possible y. For cubefull endpoints, each coefficient divides the square of
its own base. This gives a bound on y from d alone, at every height.
-/

namespace Erdos366CubePartGaps

theorem gap_divisor {A h y d e : ℤ} (he : e^2=1)
    (hp : A*(y+d)^3-(A+h)*y^3=e) :
    3*y^2+3*d*y+d^2 ∣ h^2*d^6+27 := by
  let g := 3*y^2+3*d*y+d^2
  let t := 2*y+d
  have hlin : g*(3*A*d-h*(y-d))=h*d^2*t+3*e := by
    rw [←hp]
    dsimp [g,t]
    ring
  have hquad : 3*t^2+d^2=4*g := by dsimp [g,t]; ring
  refine ⟨4*h^2*d^4-3*(h*d^2*t-3*e)*(3*A*d-h*(y-d)),?_⟩
  change h^2*d^6+27=g*_
  calc
    h^2*d^6+27 = h^2*d^6+27*e^2 := by rw [he]; ring
    _ = (h*d^2)^2*(3*t^2+d^2)-3*(h*d^2*t-3*e)*(h*d^2*t+3*e) := by ring
    _ = _ := by rw [hquad,←hlin]; ring

/-- The square test recovers the smaller base from the divisor. -/
theorem gap_square (y d : ℤ) :
    4*(3*y^2+3*d*y+d^2)-d^2=3*(2*y+d)^2 := by ring

private def errorPolynomial (y d : ℤ) :=
  d^4*(d^4+8*d^3*y+28*d^2*y^2+40*d*y^3+20*y^4)

private theorem residual_nonzero {A h y d C D e : ℤ} (hd : 2≤d) (he : e^2=1)
    (hA : A*C=(y+d)^2) (hB : (A+h)*D=y^2)
    (hp : A*(y+d)^3-(A+h)*y^3=e) : h*(C-D)-15*d^2≠0 := by
  intro hk
  let g := 3*y^2+3*d*y+d^2
  have hep : e=A*d*g-h*y^3 := by rw [←hp]; dsimp [g]; ring
  have hprod : A*(A+h)*(C-D) = h*y^2+(A+h)*d*(2*y+d) := by
    calc
      _ = (A+h)*(A*C)-A*((A+h)*D) := by ring
      _ = _ := by rw [hA,hB]; ring
  have hk' : h*(C-D)=15*d^2 := by omega
  have hlin : h^2*y^2=d*(15*A*(A+h)*d-h*(A+h)*(2*y+d)) := by
    calc
      _ = h*(A*(A+h)*(C-D)-(A+h)*d*(2*y+d)) := by rw [hprod]; ring
      _ = A*(A+h)*(h*(C-D))-h*(A+h)*d*(2*y+d) := by ring
      _ = _ := by rw [hk']; ring
  have hdvd : d ∣ 1 := by
    refine ⟨A^2*d*g^2-2*A*g*h*y^3+(15*A*(A+h)*d-h*(A+h)*(2*y+d))*y^4,?_⟩
    calc
      (1:ℤ) = e^2 := he.symm
      _ = (A*d*g)^2-2*A*d*g*h*y^3+(h^2*y^2)*y^4 := by rw [hep]; ring
      _ = _ := by rw [hlin]; ring
  have := Int.le_of_dvd (by decide : (0:ℤ)<1) hdvd
  omega

private theorem residual_identity {A h y d C D e : ℤ}
    (hA : A*C=(y+d)^2) (hB : (A+h)*D=y^2)
    (hp : A*(y+d)^3-(A+h)*y^3=e) :
    (h*(C-D)-15*d^2)*((y+d)^3*y^3) =
      errorPolynomial y d-e*(C*(y+d)^3-D*y^3) := by
  let x := y+d
  let B := A+h
  have hCB : C*B*y^3=x^5-e*C := by
    calc
      _ = C*(A*x^3-e) := by dsimp [B,x]; rw [←hp]; ring
      _ = A*C*x^3-e*C := by ring
      _ = _ := by rw [hA]; dsimp [x]; ring
  have hDA : D*A*x^3=y^5+e*D := by
    calc
      _ = D*(B*y^3+e) := by dsimp [B,x]; rw [←hp]; ring
      _ = (A+h)*D*y^3+e*D := by dsimp [B]; ring
      _ = _ := by rw [hB]; ring
  have hK : h*(C-D)-15*d^2 = C*B+D*A-x^2-y^2-15*d^2 := by
    change _=C*(A+h)+D*A-(y+d)^2-y^2-15*d^2
    rw [←hA,←hB]
    ring
  rw [hK]
  change _*(x^3*y^3)=_
  calc
    _ = (C*B*y^3)*x^3+(D*A*x^3)*y^3-(x^2+y^2+15*d^2)*(x^3*y^3) := by ring
    _ = _ := by rw [hCB,hDA]; dsimp [x,errorPolynomial]; ring

set_option maxHeartbeats 2000000 in
private theorem error_bound {y d : ℤ} (hd : 2≤d) (hy : 5*d^2≤y) :
    errorPolynomial y d+(y+d)^5+y^5 < (y+d)^3*y^3 := by
  let z := d-2
  let w := y-5*d^2
  have hz : 0≤z := by dsimp [z]; omega
  have hw : 0≤w := by dsimp [w]; omega
  have dd : d=z+2 := by dsimp [z]; ring
  have yy : y=5*d^2+w := by dsimp [w]; ring
  rw [yy,dd]
  apply sub_pos.mp
  unfold errorPolynomial
  ring_nf
  positivity

private theorem residual_window {A h y d C D e T : ℤ} (ha : 0<A) (hb : 0<A+h) (hy : 0<y)
    (hd : 2≤d) (hC : 0<C) (hD : 0<D) (he : e^2=1)
    (hA : A*C=(y+d)^2) (hB : (A+h)*D=y^2) (hp : A*(y+d)^3-(A+h)*y^3=e)
    (hbound : errorPolynomial y d+(y+d)^5+y^5<T*((y+d)^3*y^3)) :
    -T<h*(C-D)-15*d^2 ∧ h*(C-D)-15*d^2<T := by
  let x := y+d
  let k := h*(C-D)-15*d^2
  have hx : 0<x := by dsimp [x]; omega
  have hca : C≤x^2 := by
    change C≤(y+d)^2
    nlinarith only [hA,mul_nonneg (show 0≤A-1 by omega) hC.le]
  have hda : D≤y^2 := by
    nlinarith only [hB,mul_nonneg (show 0≤A+h-1 by omega) hD.le]
  have hcx : C*x^3≤x^5 := by
    calc
      _ ≤ x^2*x^3 := mul_le_mul_of_nonneg_right hca (pow_nonneg hx.le 3)
      _ = _ := by ring
  have hdy : D*y^3≤y^5 := by
    calc
      _ ≤ y^2*y^3 := mul_le_mul_of_nonneg_right hda (pow_nonneg hy.le 3)
      _ = _ := by ring
  have hP : 0≤errorPolynomial y d := by unfold errorPolynomial; positivity
  have hN : 0<x^3*y^3 := by positivity
  change errorPolynomial y d+x^5+y^5<T*(x^3*y^3) at hbound
  have heq : k*(x^3*y^3)=errorPolynomial y d-e*(C*x^3-D*y^3) := residual_identity hA hB hp
  have hCD : 0≤C*x^3 := by positivity
  have hDD : 0≤D*y^3 := by positivity
  have hs : e=1 ∨ e= -1 := by
    have he' : (e-1)*(e+1)=0 := by nlinarith
    rcases mul_eq_zero.mp he' with h|h <;> omega
  have hl : -(T*(x^3*y^3))<k*(x^3*y^3) ∧ k*(x^3*y^3)<T*(x^3*y^3) := by
    rcases hs with rfl|rfl <;> rw [heq] <;> constructor <;> linarith
  change -T<k ∧ k<T
  constructor
  · by_contra! h
    have := mul_le_mul_of_nonneg_right h hN.le
    linarith
  · by_contra! h
    have := mul_le_mul_of_nonneg_right h hN.le
    linarith

/-- If the positive coefficients each divide the square of their own base,
the smaller base is below five times the square of their gap. -/
theorem root_gap_bound {A h y d C D e : ℤ} (ha : 0<A) (hb : 0<A+h) (hy : 0<y)
    (hd : 2≤d) (hC : 0<C) (hD : 0<D) (he : e^2=1)
    (hA : A*C=(y+d)^2) (hB : (A+h)*D=y^2)
    (hp : A*(y+d)^3-(A+h)*y^3=e) : y<5*d^2 := by
  by_contra! hlarge
  have hw := residual_window (T:=1) ha hb hy hd hC hD he hA hB hp
    (by simpa using error_bound hd hlarge)
  have hn := residual_nonzero hd he hA hB hp
  omega

/-- For a base gap of one the smaller base is at most eleven. -/
theorem unit_root_gap_bound {A B y C e : ℤ} (ha : 0<A) (hC : 0<C) (he : e^2=1)
    (hA : A*C=(y+1)^2) (hp : A*(y+1)^3-B*y^3=e) : y<12 := by
  by_contra! hy
  have hc : C≤(y+1)^2 := by
    nlinarith only [hA,mul_nonneg (show 0≤A-1 by omega) hC.le]
  let k := C*B-(y^2+5*y+10)
  let t := 10*y^2+5*y+1
  have heq : k*y^3=t-e*C := by
    have hcB : C*B*y^3=(y+1)^5-e*C := by
      calc
        _ = C*(A*(y+1)^3-e) := by rw [←hp]; ring
        _ = (A*C)*(y+1)^3-e*C := by ring
        _ = _ := by rw [hA]; ring
    dsimp [k,t]
    nlinarith only [hcB]
  have hlow : (y+1)^2<t := by dsimp [t]; nlinarith [sq_nonneg y]
  have hhigh : t+(y+1)^2<y^3 := by
    let w := y-12
    have hw : 0≤w := by dsimp [w]; omega
    have h : y=w+12 := by dsimp [w]; ring
    dsimp [t]
    rw [h]
    apply sub_pos.mp
    ring_nf
    positivity
  have hs : e=1 ∨ e= -1 := by
    have he' : (e-1)*(e+1)=0 := by nlinarith
    rcases mul_eq_zero.mp he' with h|h <;> omega
  have hr : 0<k*y^3 ∧ k*y^3<y^3 := by
    rcases hs with rfl|rfl <;> rw [heq] <;> constructor <;> linarith
  have hy3 : 0<y^3 := by positivity
  by_cases hk : 0<k
  · have := mul_le_mul_of_nonneg_right (show 1≤k by omega) hy3.le
    linarith
  · have := mul_nonpos_of_nonpos_of_nonneg (le_of_not_gt hk) hy3.le
    linarith

private theorem fifth_error_bound {d y : ℤ} (hd : 2≤d) (hy : 0<y) (hl : 32*d^3≤y^2) :
    errorPolynomial y d+(y+d)^5+y^5 < (8*d-1)*((y+d)^3*y^3) := by
  have h23 : d^2≤d^3 := by nlinarith only [mul_nonneg (sq_nonneg d) (show 0≤d-1 by omega)]
  have hd2 : 4≤d^2 := by nlinarith only [mul_nonneg (show 0≤d-2 by omega) (show 0≤d+2 by omega)]
  have hy8 : 8≤y := by
    by_contra! h
    have := mul_nonneg (show 0≤7-y by omega) (show 0≤7+y by omega)
    nlinarith only [this,hl,hd2,h23]
  have hdy : d≤y := by
    by_contra! h
    have := mul_nonneg (show 0≤d-y by omega) (show 0≤d+y by omega)
    nlinarith only [this,hl,hd2,h23]
  have hF : errorPolynomial y d≤97*d^4*y^4 := by
    let w := y-d
    have hw : 0≤w := by dsimp [w]; omega
    have h : y=w+d := by dsimp [w]; ring
    rw [h]
    apply sub_nonneg.mp
    unfold errorPolynomial
    ring_nf
    positivity
  have hF' : 97*d^4*y^4≤4*d*y^6 := by
    nlinarith only [mul_nonneg (show 0≤d*y^4 by positivity) (show 0≤y^2-32*d^3 by linarith),
      show 0≤d^4*y^4 by positivity]
  have hX : (y+d)^5≤(2*y)^5 := by gcongr; omega
  have h33 : 33≤3*d*y := by
    calc (33:ℤ) ≤ 3*2*8 := by decide
         _ ≤ _ := by gcongr
  have hY := mul_le_mul_of_nonneg_right h33 (show 0≤y^5 by positivity)
  have hbase : y^6≤(y+d)^3*y^3 := by
    calc y^6 = y^3*y^3 := by ring
         _ ≤ _ := by gcongr; omega
  have hcrit : 7*d*y^6 < (8*d-1)*((y+d)^3*y^3) := by
    calc _ < (8*d-1)*y^6 := mul_lt_mul_of_pos_right (by omega) (by positivity)
         _ ≤ _ := mul_le_mul_of_nonneg_left hbase (by omega)
  linarith

private theorem square_separation {w d : ℤ} (hd : 2≤d) (hn : w^2≠(4*d)^2) :
    w^2-(4*d)^2≤ -(8*d-1) ∨ 8*d-1≤w^2-(4*d)^2 := by
  have nonnegative (t : ℤ) (ht : 0≤t) (ht' : t^2≠(4*d)^2) :
      t^2-(4*d)^2≤ -(8*d-1) ∨ 8*d-1≤t^2-(4*d)^2 := by
    have htne : t≠4*d := fun h => ht' (congrArg (fun v : ℤ => v^2) h)
    by_cases h : t<4*d
    · left
      have hsq : t^2≤(4*d-1)^2 := by gcongr; omega
      linarith
    · right
      have hsq : (4*d+1)^2≤t^2 := by gcongr; omega
      linarith
  by_cases hw : 0≤w
  · exact nonnegative w hw hn
  · simpa using nonnegative (-w) (by omega) (by simpa using hn)

/-- On the fifth-power branch of the cube representation the smaller base
satisfies a cubic bound on its square. All four factors may vary. -/
theorem fifth_power_gap {a b u v : ℤ} (ha : 0<a) (hb : 0<b) (hu : 0<u) (hv : 0<v)
    (hd : 2≤a*u-b*v) (he : (a^5*u^3-b^5*v^3)^2=1) :
    (b*v)^2<32*(a*u-b*v)^3 := by
  let y := b*v
  let d := a*u-y
  let h := b^2-a^2
  let e := a^5*u^3-b^5*v^3
  have hx : y+d=a*u := by dsimp [d]; ring
  have hA : a^2*u^2=(y+d)^2 := by rw [hx]; ring
  have hB : (a^2+h)*v^2=y^2 := by dsimp [h,y]; ring
  have hp : a^2*(y+d)^3-(a^2+h)*y^3=e := by rw [hx]; dsimp [h,y,e]; ring
  have hz : h*(u^2-v^2)-15*d^2=(b*u-a*v)^2-(4*d)^2 := by dsimp [h,d,y]; ring
  have hn := residual_nonzero hd he hA hB hp
  rw [hz] at hn
  have hs := square_separation hd (sub_ne_zero.mp hn)
  by_contra! hlarge
  have bound := fifth_error_bound hd (show 0<y by dsimp [y]; positivity) hlarge
  have hpos : 0<a^2+h := by dsimp [h]; rw [add_sub_cancel]; positivity
  have hw := residual_window (T:=8*d-1) (by positivity) hpos (show 0<y by dsimp [y]; positivity)
    hd (show 0<u^2 by positivity) (show 0<v^2 by positivity) he hA hB hp bound
  rw [hz] at hw
  rcases hs with hl|hr
  · exact (not_le_of_gt hw.1) hl
  · exact (not_le_of_gt hw.2) hr

/-- The cube root of the largest perfect cube dividing n. -/
def cubeBase (n : ℕ) := ∏ p ∈ n.primeFactors, p^(n.factorization p / 3)

/-- The factor remaining after the largest cube dividing n is removed. -/
def cubePart (n : ℕ) := ∏ p ∈ n.primeFactors, p^(n.factorization p % 3)

theorem canonical_factors {n : ℕ} (hn : 0<n) (hf : Nat.Full 3 n) :
    0<cubeBase n ∧ 0<cubePart n ∧ cubePart n*(cubeBase n)^3=n ∧
    ∃ C>0, cubePart n*C=(cubeBase n)^2 := by
  have pp (p : ℕ) (hp : p∈n.primeFactors) := Nat.prime_of_mem_primeFactors hp
  have hbase : 0<cubeBase n := Finset.prod_pos (fun p hp => pow_pos (pp p hp).pos _)
  have hpart : 0<cubePart n := Finset.prod_pos (fun p hp => pow_pos (pp p hp).pos _)
  refine ⟨hbase,hpart,?_,?_⟩
  · calc
      cubePart n*(cubeBase n)^3 = ∏ p ∈ n.primeFactors, p^n.factorization p := by
        unfold cubeBase cubePart
        rw [←Finset.prod_pow,←Finset.prod_mul_distrib]
        apply Finset.prod_congr rfl
        intro p hp
        rw [←pow_mul,←pow_add]
        congr 1
        omega
      _ = n := (Nat.prod_primeFactors_pow_factorization hn.ne').symm
  · let c (p : ℕ) := p^(2*(n.factorization p/3)-n.factorization p%3)
    refine ⟨∏ p ∈ n.primeFactors,c p,Finset.prod_pos (fun p hp => pow_pos (pp p hp).pos _),?_⟩
    unfold cubeBase cubePart
    rw [←Finset.prod_pow,←Finset.prod_mul_distrib]
    apply Finset.prod_congr rfl
    intro p hp
    have h3 : 3≤n.factorization p := ((pp p hp).pow_dvd_iff_le_factorization hn.ne').mp (hf p hp)
    unfold c
    rw [←pow_add,←pow_mul]
    congr 1
    omega

/-- Consecutive positive cubefull integers have distinct canonical cube bases. -/
theorem consecutive_bases_ne {m n : ℕ} (hm : 0<m) (hn : 0<n) (fm : Nat.Full 3 m)
    (fn : Nat.Full 3 n) (hadj : m+1=n ∨ n+1=m) : cubeBase m≠cubeBase n := by
  intro same
  obtain ⟨_,_,hM,C,_,hAC⟩ := canonical_factors hm fm
  obtain ⟨_,_,hN,D,_,hBD⟩ := canonical_factors hn fn
  have divides {t : ℕ} (ht : cubePart t*(cubeBase t)^3=t) : cubeBase t ∣ t := by
    refine ⟨cubePart t*(cubeBase t)^2,ht.symm.trans ?_⟩
    ring
  have dm := divides hM
  have dn : cubeBase m ∣ n := by rw [same]; exact divides hN
  have done : cubeBase m ∣ 1 := by
    rcases hadj with h|h
    · apply (Nat.dvd_add_iff_right dm).mpr
      rwa [h]
    · apply (Nat.dvd_add_iff_right dn).mpr
      rwa [h]
  have bx := Nat.eq_one_of_dvd_one done
  have by' := same.symm.trans bx
  have am := Nat.eq_one_of_dvd_one (show cubePart m ∣ 1 from ⟨C,by simpa [bx] using hAC.symm⟩)
  have bn := Nat.eq_one_of_dvd_one (show cubePart n ∣ 1 from ⟨D,by simpa [by'] using hBD.symm⟩)
  have hm1 : m=1 := by simpa [am,bx] using hM.symm
  have hn1 : n=1 := by simpa [bn,by'] using hN.symm
  omega

/-- Put the endpoint with the larger canonical cube base first. Both
orientations of consecutive cubefull integers satisfy the same bounds. -/
theorem consecutive_base_gap {m n : ℕ} (hm : 0<m) (hn : 0<n) (fm : Nat.Full 3 m)
    (fn : Nat.Full 3 n) (hadj : m+1=n ∨ n+1=m) (hbase : cubeBase n<cubeBase m) :
    let d := cubeBase m-cubeBase n
    (d=1 → cubeBase n<12) ∧ (2≤d → cubeBase n<5*d^2) := by
  dsimp only
  obtain ⟨hx,hA,hM,C,hC,hAC⟩ := canonical_factors hm fm
  obtain ⟨hy,hB,hN,D,hD,hBD⟩ := canonical_factors hn fn
  let x : ℤ := cubeBase m
  let y : ℤ := cubeBase n
  let A : ℤ := cubePart m
  let B : ℤ := cubePart n
  let d : ℤ := x-y
  let e : ℤ := (m:ℤ)-n
  have hd : d=((cubeBase m-cubeBase n:ℕ):ℤ) := by
    dsimp [d,x,y]; rw [Nat.cast_sub hbase.le]
  have he : e^2=1 := by
    have he' : e=1 ∨ e= -1 := by dsimp [e]; omega
    rcases he' with h|h <;> rw [h] <;> decide
  have hxy : y+d=x := by dsimp [d]; ring
  have hA' : A*(C:ℤ)=(y+d)^2 := by rw [hxy]; dsimp [A,x]; exact_mod_cast hAC
  have hB' : (A+(B-A))*(D:ℤ)=y^2 := by rw [add_sub_cancel]; dsimp [B,y]; exact_mod_cast hBD
  have hp : A*(y+d)^3-(A+(B-A))*y^3=e := by
    rw [hxy,add_sub_cancel]
    dsimp [A,B,x,y,e]
    exact_mod_cast congrArg₂ (fun a b : ℤ => a-b)
      (show ((cubePart m:ℤ)*(cubeBase m:ℤ)^3)=(m:ℤ) by exact_mod_cast hM)
      (show ((cubePart n:ℤ)*(cubeBase n:ℤ)^3)=(n:ℤ) by exact_mod_cast hN)
  have ha : 0<A := by dsimp [A]; exact_mod_cast hA
  have hb : 0<A+(B-A) := by rw [add_sub_cancel]; dsimp [B]; exact_mod_cast hB
  have cy : 0<y := by dsimp [y]; exact_mod_cast hy
  have cc : 0<(C:ℤ) := by exact_mod_cast hC
  have cd : 0<(D:ℤ) := by exact_mod_cast hD
  constructor
  · intro h
    have h1 : d=1 := by rw [hd,h]; rfl
    rw [h1] at hp hA'
    have ht := unit_root_gap_bound ha cc he hA' hp
    dsimp [y] at ht
    exact_mod_cast ht
  · intro h
    have dd : 2≤d := by rw [hd]; exact_mod_cast h
    have ht := root_gap_bound ha hb cy dd cc cd he hA' hB' hp
    rw [hd] at ht
    dsimp [y] at ht
    exact_mod_cast ht

/-- Every coefficient dividing the square of its base gives a cubefull integer. -/
theorem cube_coefficient_full {A x : ℕ} (hA : A ∣ x^2) : Nat.Full 3 (A*x^3) := by
  intro p hp
  have pp := Nat.prime_of_mem_primeFactors hp
  have hd := Nat.dvd_of_mem_primeFactors hp
  have hpx : p ∣ x := by
    rcases pp.dvd_mul.mp hd with h|h
    · exact pp.dvd_of_dvd_pow (h.trans hA)
    · exact pp.dvd_of_dvd_pow h
  exact (pow_dvd_pow_of_dvd hpx 3).trans (Nat.dvd_mul_left _ _)

/-- The original existential statement is equivalent to an explicit search
whose domain for each prescribed positive base gap is finite. -/
theorem consecutive_iff_bounded_bases :
    (∃ n>0, Nat.Full 3 n ∧ Nat.Full 3 (n+1)) ↔
    ∃ x y A B : ℕ, 0<y ∧ y<x ∧ 0<A ∧ 0<B ∧ A ∣ x^2 ∧ B ∣ y^2 ∧
      (A*x^3+1=B*y^3 ∨ B*y^3+1=A*x^3) ∧
      (x-y=1 → y<12) ∧ (2≤x-y → y<5*(x-y)^2) := by
  constructor
  · rintro ⟨k,hk,f,g⟩
    obtain ⟨m,n,hm,hn,fm,fn,adj,lt⟩ : ∃ m n : ℕ, 0<m ∧ 0<n ∧ Nat.Full 3 m ∧ Nat.Full 3 n ∧
        (m+1=n ∨ n+1=m) ∧ cubeBase n<cubeBase m := by
      have hsucc := Nat.succ_pos k
      have hne := consecutive_bases_ne hk hsucc f g (Or.inl rfl)
      rcases lt_or_gt_of_ne hne with lt|gt
      · exact ⟨k+1,k,hsucc,hk,g,f,Or.inr rfl,lt⟩
      · exact ⟨k,k+1,hk,hsucc,f,g,Or.inl rfl,gt⟩
    obtain ⟨_,hA,hM,C,_,hAC⟩ := canonical_factors hm fm
    obtain ⟨hy,hB,hN,D,_,hBD⟩ := canonical_factors hn fn
    refine ⟨cubeBase m,cubeBase n,cubePart m,cubePart n,hy,lt,hA,hB,⟨C,hAC.symm⟩,⟨D,hBD.symm⟩,
      ?_,consecutive_base_gap hm hn fm fn adj lt⟩
    rw [hM,hN]
    exact adj
  · rintro ⟨x,y,A,B,hy,hxy,hA,hB,hax,hby,hadj,_,_⟩
    have hx := hy.trans hxy
    rcases hadj with h|h
    · exact ⟨A*x^3,by positivity,cube_coefficient_full hax,h ▸ cube_coefficient_full hby⟩
    · exact ⟨B*y^3,by positivity,cube_coefficient_full hby,h ▸ cube_coefficient_full hax⟩

end Erdos366CubePartGaps

#print axioms Erdos366CubePartGaps.gap_divisor
#print axioms Erdos366CubePartGaps.gap_square
#print axioms Erdos366CubePartGaps.root_gap_bound
#print axioms Erdos366CubePartGaps.fifth_power_gap
#print axioms Erdos366CubePartGaps.consecutive_bases_ne
#print axioms Erdos366CubePartGaps.consecutive_base_gap
#print axioms Erdos366CubePartGaps.consecutive_iff_bounded_bases
