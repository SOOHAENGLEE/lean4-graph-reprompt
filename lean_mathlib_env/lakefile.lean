import Lake
open Lake DSL

package «dynadag_infotree_v415» where
  leanOptions := #[
    ⟨`pp.unicode.fun, true⟩,
    ⟨`autoImplicit, false⟩
  ]

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "v4.15.0"

@[default_target]
lean_exe «InfoTreeDAGWorker» where
  srcDir := "src"
  root := `InfoTreeDAGWorker
  supportInterpreter := true
