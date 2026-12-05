import Mathlib

open SimpleGraph

/--
Prove that the removal of an edge from a tree leaves a forest of two trees.
-/
theorem brualdi_ch11_59 {V : Type*} [Fintype V] [DecidableEq V]
    (T : SimpleGraph V) (hT : IsTree T) (e : Sym2 V) (he : e ∈ T.edgeSet) :
    (T.deleteEdges {e}).IsAcyclic ∧
    Nat.card (T.deleteEdges {e}).ConnectedComponent = 2 := by sorry
