import CubePartGaps

/-! A finite certificate for gaps between the largest cube divisors of
consecutive cubefull integers. All computations are evaluated by Lean's kernel. -/

namespace Erdos366CubeBaseCertificate

open Erdos366CubePartGaps

private def coefficient (x y c : ℕ) (e : ℤ) : Bool :=
  let right : ℤ := (x^2/c*x^3 : ℕ)-e
  decide (0<c ∧ c≤x^2 ∧ x^2%c=0 ∧ (y:ℤ)^3 ∣ right ∧
    0<right/(y:ℤ)^3 ∧ right/(y:ℤ)^3 ∣ (y:ℤ)^2)

private def witnessForSign (x y : ℕ) (e : ℤ) : Bool :=
  let residue := ((e*(x:ℤ)^5)%(y:ℤ)^3).toNat
  (List.range (x^2/y^3+1)).any fun q => coefficient x y (residue+y^3*q) e

private theorem witnessForSign_complete {x y A B C D : ℕ} {e : ℤ}
    (hy : 0<y) (ha : 0<A) (hb : 0<B) (hc : 0<C) (he : e^2=1)
    (hAC : A*C=x^2) (hBD : B*D=y^2) (hp : (A:ℤ)*(x:ℤ)^3-(B:ℤ)*(y:ℤ)^3=e) :
    witnessForSign x y e=true := by
  have ac : (A:ℤ)*C=(x:ℤ)^2 := by exact_mod_cast hAC
  have key : (C:ℤ)=e*(x:ℤ)^5+(-e*(C:ℤ)*B)*(y:ℤ)^3 := by
    calc
      (C:ℤ) = e^2*C := by rw [he]; ring
      _ = e*(C*((A:ℤ)*(x:ℤ)^3-(B:ℤ)*(y:ℤ)^3)) := by rw [hp]; ring
      _ = e*((A*C:ℤ)*(x:ℤ)^3)+(-e*C*B)*(y:ℤ)^3 := by ring
      _ = _ := by rw [ac]; ring
  have modcast : ((C%y^3:ℕ):ℤ)=(e*(x:ℤ)^5)%(y:ℤ)^3 := by
    have h := congrArg (fun z : ℤ => z%(y:ℤ)^3) key
    change (C:ℤ)%(y:ℤ)^3=(e*(x:ℤ)^5+(-e*(C:ℤ)*B)*(y:ℤ)^3)%(y:ℤ)^3 at h
    rw [Int.add_mul_emod_self_right] at h
    push_cast
    exact h
  have residue : C%y^3=((e*(x:ℤ)^5)%(y:ℤ)^3).toNat := by
    exact congrArg Int.toNat modcast
  have cl : C≤x^2 := by
    calc C = 1*C := by simp
         _ ≤ A*C := Nat.mul_le_mul_right _ ha
         _ = x^2 := hAC
  have cq : x^2/C=A := by rw [←hAC,Nat.mul_div_cancel _ hc]
  have cm : x^2%C=0 := by rw [←hAC,Nat.mul_mod_left]
  have hr : ((x^2/C*x^3:ℕ):ℤ)-e=(B:ℤ)*(y:ℤ)^3 := by rw [cq]; push_cast; linarith
  have hdiv : (B:ℤ) ∣ (y:ℤ)^2 := ⟨D,by exact_mod_cast hBD.symm⟩
  have hroot : (y:ℤ)^3≠0 := by positivity
  have bh : 0<(B:ℤ) := by exact_mod_cast hb
  unfold witnessForSign
  apply List.any_eq_true.mpr
  refine ⟨C/y^3,List.mem_range.mpr (Nat.lt_succ_of_le (Nat.div_le_div_right cl)),?_⟩
  rw [←residue,Nat.mod_add_div]
  unfold coefficient
  dsimp only
  rw [hr,Int.mul_ediv_cancel _ hroot]
  exact decide_eq_true ⟨hc,cl,cm,dvd_mul_left _ _,bh,hdiv⟩

private def limit (d : ℕ) := if d=1 then 12 else 5*d^2

private def clearGap (d : ℕ) : Bool :=
  (List.range (limit d)).all fun y => decide (y=0) ||
    !(witnessForSign (y+d) y 1 || witnessForSign (y+d) y (-1))

set_option maxRecDepth 80000 in
set_option maxHeartbeats 50000000 in
private theorem checked : (List.range 65).all clearGap=true := by decide +kernel

/-- At every height, the canonical cube bases of consecutive cubefull integers
must differ by more than sixty-four. The larger base is named first. -/
theorem consecutive_gap_gt_sixty_four {m n : ℕ} (hm : 0<m) (hn : 0<n) (fm : Nat.Full 3 m)
    (fn : Nat.Full 3 n) (hadj : m+1=n ∨ n+1=m) (hbase : cubeBase n<cubeBase m) :
    64<cubeBase m-cubeBase n := by
  by_contra! hsmall
  let d := cubeBase m-cubeBase n
  have hd : d<65 := by dsimp [d]; omega
  have hdpos : 0<d := by dsimp [d]; omega
  have bounds := consecutive_base_gap hm hn fm fn hadj hbase
  have hl : cubeBase n<limit d := by
    unfold limit
    split <;> rename_i h
    · exact bounds.1 h
    · exact bounds.2 (show 2≤d by omega)
  have hclear := List.all_eq_true.mp checked d (List.mem_range.mpr hd)
  have hyclear := List.all_eq_true.mp hclear (cubeBase n) (List.mem_range.mpr hl)
  obtain ⟨_,ha,hM,C,hc,hAC⟩ := canonical_factors hm fm
  obtain ⟨hy,hb,hN,D,_,hBD⟩ := canonical_factors hn fn
  have bases : cubeBase n+d=cubeBase m := by dsimp [d]; omega
  have hp : (cubePart m:ℤ)*(cubeBase m:ℤ)^3-(cubePart n:ℤ)*(cubeBase n:ℤ)^3=(m:ℤ)-n := by
    exact congrArg₂ (fun s t : ℤ => s-t)
      (show (cubePart m:ℤ)*(cubeBase m:ℤ)^3=m by exact_mod_cast hM)
      (show (cubePart n:ℤ)*(cubeBase n:ℤ)^3=n by exact_mod_cast hN)
  have he : (m:ℤ)-n=1 ∨ (m:ℤ)-n= -1 := by omega
  have he2 : ((m:ℤ)-n)^2=1 := by rcases he with h|h <;> rw [h] <;> decide
  have hit := witnessForSign_complete hy ha hb hc he2 hAC hBD hp
  rcases he with h|h <;> rw [h] at hit <;> simp [hy.ne',bases,hit] at hyclear

end Erdos366CubeBaseCertificate

#print axioms Erdos366CubeBaseCertificate.consecutive_gap_gt_sixty_four
