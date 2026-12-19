import Mathlib.Algebra.Order.Ring.Nat

namespace Erdos366PrimeFamily

private theorem residueTable : ∀ p u v : Fin 9,
    ((16 * u.val^3 + 1) % 9 = (p.val^4 * v.val^3) % 9 ∨
     (p.val^4 * v.val^3 + 1) % 9 = (16 * u.val^3) % 9) →
    p.val = 1 ∨ p.val = 8 := by decide +kernel

/-- The coefficient restriction holds for every natural p, including prime p. -/
theorem coefficient_mod_nine (p u v : Nat)
    (h : 16 * u^3 + 1 = p^4 * v^3 ∨ p^4 * v^3 + 1 = 16 * u^3) :
    p % 9 = 1 ∨ p % 9 = 8 := by
  have hl : 16 * (u%9)^3 % 9 = 16 * u^3 % 9 := by
    rw [Nat.mul_mod, ← Nat.pow_mod, ← Nat.mul_mod]
  have hr : (p%9)^4 * (v%9)^3 % 9 = p^4 * v^3 % 9 := by
    rw [Nat.mul_mod, ← Nat.pow_mod, ← Nat.pow_mod, ← Nat.mul_mod]
  apply residueTable ⟨p % 9, Nat.mod_lt _ (by decide)⟩
    ⟨u % 9, Nat.mod_lt _ (by decide)⟩ ⟨v % 9, Nat.mod_lt _ (by decide)⟩
  change (16 * (u%9)^3 + 1) % 9 = (p%9)^4 * (v%9)^3 % 9 ∨
    ((p%9)^4 * (v%9)^3 + 1) % 9 = 16 * (u%9)^3 % 9
  rcases h with h | h
  · left
    rw [← Nat.mod_add_mod (16 * (u%9)^3) 9 1, hl, Nat.mod_add_mod, hr, h]
  · right
    rw [← Nat.mod_add_mod ((p%9)^4 * (v%9)^3) 9 1, hr, Nat.mod_add_mod, hl, h]

end Erdos366PrimeFamily
#print axioms Erdos366PrimeFamily.coefficient_mod_nine
