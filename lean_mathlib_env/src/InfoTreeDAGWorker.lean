import Lean

open Lean Elab Meta

namespace DynaDAGV415

def strContains (s sub : String) : Bool := (s.splitOn sub).length > 1

/-- Byte-preserving import masker: preserves exact UTF-8 byte offsets and line numbers 1:1. -/
def maskValidImports (env : Environment) (code : String) : Except String String := do
  let lines := code.splitOn "\n"
  let mut outLines : Array String := #[]
  let mut inHeader := true
  for line in lines do
    let trimmed := line.trimLeft
    if inHeader && (trimmed.isEmpty || trimmed.startsWith "--" || trimmed.startsWith "/-") then
      outLines := outLines.push line
    else if inHeader && trimmed.startsWith "import " then
      let rest := (trimmed.drop 7).trim
      let modStr := (rest.splitOn " ").headD "" |>.trim
      if modStr.isEmpty then
        outLines := outLines.push line
      else
        let modName := modStr.toName
        if env.header.moduleNames.contains modName then
          let nBytes := line.utf8ByteSize
          if nBytes >= 2 then
            outLines := outLines.push ("--" ++ String.mk (List.replicate (nBytes - 2) ' '))
          else
            outLines := outLines.push line
        else
          throw s!"missing_import:{modStr}"
    else
      inHeader := false
      outLines := outLines.push line
  return "\n".intercalate outLines.toList

/-- Find first `:` (before assign) and top-level `:=` / `from` / `by` atom byte spans. -/
partial def findHeaderTokens (stx : Syntax) : Option (Nat × Nat) × Option (Nat × Nat) :=
  let rec walk (s : Syntax) (colon? assign? : Option (Nat × Nat)) :=
    if s.isAtom then
      let val := s.getAtomVal
      if let (some p, some e) := (s.getPos? true, s.getTailPos? true) then
        if val == ":" && colon?.isNone then
          (some (p.byteIdx, e.byteIdx), assign?)
        else if (val == ":=" || val == "from" || val == "by") && assign?.isNone then
          (colon?, some (p.byteIdx, e.byteIdx))
        else
          (colon?, assign?)
      else
        (colon?, assign?)
    else
      s.getArgs.foldl (fun (c, a) ch =>
        if a.isSome then (c, a) else walk ch c a) (colon?, assign?)
  walk stx none none

def skipWsByte (code : String) (idx : Nat) : Nat :=
  let bytes := code.toUTF8
  let rec go (i : Nat) : Nat :=
    if i < bytes.size then
      let b := bytes.get! i
      if b == 32 || b == 9 || b == 10 || b == 13 then go (i + 1) else i
    else i
  go idx

def checkSpanHasError (msgs : List (Nat × Nat × Bool)) (s e : Nat) : Bool :=
  msgs.any fun (ms, me, isErr) => isErr && ms < e && me > s

def extractFVarList (e : Expr) : MetaM (Array String) := do
  let ei ← instantiateMVars e
  let col := Lean.collectFVars {} ei
  return col.fvarIds.map (fun f => f.name.toString)

def extractConstList (e : Expr) : MetaM (Array String) := do
  let ei ← instantiateMVars e
  return ei.getUsedConstants.map (fun n => n.toString)

def getExprMVarArray (e : Expr) : MetaM (Array Name) := do
  let ei ← instantiateMVars e
  return (← Meta.getMVars ei).map (·.name)

def collectGoalFullMVars (mvarId : MVarId) : MetaM (Array Name) := do
  mvarId.withContext do
    let mut out : Array Name := #[]
    let tgt ← instantiateMVars (← mvarId.getType)
    out := out ++ (← Meta.getMVars tgt).map (·.name)
    for d? in (← getLCtx).decls do
      if let some d := d? then
        let dt ← instantiateMVars d.type
        out := out ++ (← Meta.getMVars dt).map (·.name)
        if let some val := d.value? then
          let dv ← instantiateMVars val
          out := out ++ (← Meta.getMVars dv).map (·.name)
    return out

structure OpenGoalJson where
  mvarId   : String
  targetPP : String
  fvars    : Array String
  consts   : Array String
  mvars    : Array String

def openGoalToJson (g : OpenGoalJson) : Json :=
  Json.mkObj [
    ("mvar_id", Json.str g.mvarId),
    ("target_pp", Json.str g.targetPP),
    ("fvars", Json.arr (g.fvars.map Json.str)),
    ("consts", Json.arr (g.consts.map Json.str)),
    ("mvars", Json.arr (g.mvars.map Json.str))
  ]

/-- Collect open frontier goal contexts from `sorry` tactics or remaining `tacticSeq` goals. -/
partial def collectOpenGoalContexts (ctx? : Option ContextInfo) (t : InfoTree)
    (acc : Array (ContextInfo × MVarId)) : Array (ContextInfo × MVarId) :=
  match t with
  | .hole _ => acc
  | .context i child => collectOpenGoalContexts (i.mergeIntoOuter? ctx?) child acc
  | .node info children =>
    let acc1 :=
      match info, ctx? with
      | .ofTacticInfo ti, some ctx =>
        let k := ti.stx.getKind.toString
        if k == "Lean.Parser.Tactic.tacticSorry" then
          ti.goalsBefore.foldl (fun a g => a.push ({ ctx with mctx := ti.mctxBefore }, g)) acc
        else if !ti.goalsAfter.isEmpty &&
          (k == "Lean.Parser.Tactic.tacticSeq" || k == "Lean.Parser.Tactic.tacticSeq1Indented") then
          ti.goalsAfter.foldl (fun a g => a.push ({ ctx with mctx := ti.mctxAfter }, g)) acc
        else
          acc
      | _, _ => acc
    children.foldl (fun a c => collectOpenGoalContexts ctx? c a) acc1

structure RawNodeJson where
  uid              : String
  kind             : String
  name             : String
  spanStart        : Nat
  spanEnd          : Nat
  bodyStart        : Nat
  bodyEnd          : Nat
  hasExplicitType  : Bool
  hasBindersPre    : Bool
  isProp           : Bool
  isClosed         : Bool
  hasError         : Bool
  coupledOpenMVars : Array String
  leaksFVars       : Bool
  foldable         : Bool
  fvarId           : String
  depFVars         : Array String
  usedConsts       : Array String
  explicitTypePP   : String
  explicitTypeExp  : String

def nodeToJson (n : RawNodeJson) : Json :=
  Json.mkObj [
    ("uid", Json.str n.uid),
    ("kind", Json.str n.kind),
    ("name", Json.str n.name),
    ("span_start", Json.num n.spanStart),
    ("span_end", Json.num n.spanEnd),
    ("body_start", Json.num n.bodyStart),
    ("body_end", Json.num n.bodyEnd),
    ("has_explicit_type", Json.bool n.hasExplicitType),
    ("has_binders_before_assign", Json.bool n.hasBindersPre),
    ("is_prop", Json.bool n.isProp),
    ("is_closed", Json.bool n.isClosed),
    ("has_error", Json.bool n.hasError),
    ("coupled_open_mvars", Json.arr (n.coupledOpenMVars.map Json.str)),
    ("leaks_fvars", Json.bool n.leaksFVars),
    ("foldable", Json.bool n.foldable),
    ("fvar_id", Json.str n.fvarId),
    ("dep_fvars", Json.arr (n.depFVars.map Json.str)),
    ("used_consts", Json.arr (n.usedConsts.map Json.str)),
    ("explicit_type_pp", Json.str n.explicitTypePP),
    ("explicit_type_explicit_pp", Json.str n.explicitTypeExp)
  ]

/-- Walk `InfoTree` filtered to `SourceInfo.original` spans for `have`, `let`, `suffices`, and `obtain`. -/
partial def extractTacticNodes
    (code : String)
    (errSpans : List (Nat × Nat × Bool))
    (allOpenMVars : Array Name)
    (allOpenFVars : Array Name)
    (ctx? : Option ContextInfo)
    (t : InfoTree)
    (counter : IO.Ref Nat)
    (acc : Array RawNodeJson) : IO (Array RawNodeJson) := do
  match t with
  | .hole _ => return acc
  | .context i child =>
    extractTacticNodes code errSpans allOpenMVars allOpenFVars (i.mergeIntoOuter? ctx?) child counter acc
  | .node info children =>
    let mut out := acc
    if let .ofTacticInfo ti := info then
      let k := ti.stx.getKind.toString
      let kindLabel? :=
        if k == "Lean.Parser.Tactic.tacticHave_" then some "have"
        else if k == "Lean.Parser.Tactic.tacticLet_" then some "let"
        else if k == "Lean.Parser.Tactic.tacticSuffices_" then some "suffices"
        else if k.endsWith "obtain" || strContains k "obtain" then some "obtain"
        else none
      if let some kindLabel := kindLabel? then
        if let (some sPos, some ePos) := (ti.stx.getPos? true, ti.stx.getTailPos? true) then
          let s := sPos.byteIdx
          let e := ePos.byteIdx
          let (colon?, assign?) := findHeaderTokens ti.stx
          if let some (asStart, assignEnd) := assign? then
            let bodyStart := skipWsByte code assignEnd
            let hasExplicit := colon?.isSome
            let preLimit := match colon? with | some (cs, _) => cs | none => asStart
            let headPre := code.extract ⟨s⟩ ⟨preLimit⟩
            let hasBindersPre := headPre.contains '(' || headPre.contains '{' || headPre.contains '['
            let errHere := checkSpanHasError errSpans s e
            if let (some ctx, some gBefore) := (ctx?, ti.goalsBefore.head?) then
              let nIdx ← counter.modifyGet fun c => (c, c + 1)
              let uid := s!"n{nIdx}"
              let beforeFVars ← ({ ctx with mctx := ti.mctxBefore } : ContextInfo).runMetaM {} do
                gBefore.withContext do
                  let mut fs : Array Name := #[]
                  for d? in (← getLCtx).decls do
                    if let some d := d? then fs := fs.push d.fvarId.name
                  return fs
              let res ← ({ ctx with mctx := ti.mctxAfter } : ContextInfo).runMetaM {} do
                gBefore.withContext do
                  let mut declName := "this"
                  let mut declFVar : Name := Name.anonymous
                  let mut newFVars : Array Name := #[]
                  let mut typeExpr? : Option Expr := none
                  if let some gAfter := ti.goalsAfter.head? then
                    let (dn, df, nfs, ty?) ← gAfter.withContext do
                      let lctx ← getLCtx
                      let mut dn := "this"
                      let mut df := Name.anonymous
                      let mut nfs : Array Name := #[]
                      let mut ty? : Option Expr := none
                      for d? in lctx.decls do
                        if let some d := d? then
                          if !beforeFVars.contains d.fvarId.name then
                            nfs := nfs.push d.fvarId.name
                            dn := d.userName.toString
                            df := d.fvarId.name
                            ty? := some d.type
                      return (dn, df, nfs, ty?)
                    declName := dn
                    declFVar := df
                    newFVars := nfs
                    typeExpr? := ty?
                  let mvarAssign? ← Lean.getExprMVarAssignment? gBefore
                  let mut isLetFun := false
                  let mut proofExpr? : Option Expr := none
                  if let some rawEx := mvarAssign? then
                    let ex ← instantiateMVars rawEx
                    if ex.getAppFn.constName? == some ``letFun && ex.getAppArgs.size == 4 then
                      isLetFun := true
                      let args := ex.getAppArgs
                      if typeExpr?.isNone then
                        typeExpr? := some args[0]!
                      proofExpr? := some (if kindLabel == "suffices" then args[3]! else args[2]!)
                  let finalType := (← instantiateMVars (typeExpr?.getD (← gBefore.getType)))
                  let isProp ← Meta.isProp finalType
                  let mut isClosed := false
                  let mut coupled : Array String := #[]
                  let mut depFVars : Array String := #[]
                  let mut usedConsts : Array String := #[]
                  if let some pe := proofExpr? then
                    let pei ← instantiateMVars pe
                    let pmvs ← Meta.getMVars pei
                    let peConsts ← extractConstList pei
                    let hasSorryInProof := peConsts.any (· == "sorryAx")
                    isClosed := isLetFun && pmvs.isEmpty && !errHere && !hasSorryInProof
                    for m in (← getExprMVarArray pei) do
                      if allOpenMVars.contains m then
                        coupled := coupled.push m.toString
                    for m in (← getExprMVarArray finalType) do
                      if allOpenMVars.contains m && !coupled.contains m.toString then
                        coupled := coupled.push m.toString
                    depFVars ← extractFVarList pei
                    usedConsts := peConsts
                  else
                    for m in (← getExprMVarArray finalType) do
                      if allOpenMVars.contains m then
                        coupled := coupled.push m.toString
                    usedConsts ← extractConstList finalType
                  -- C5: Guard against pattern/obtain/context-leaking destructuring binders
                  let mut leaks := false
                  if kindLabel == "obtain" then
                    leaks := newFVars.any (fun f => allOpenFVars.contains f) || !newFVars.isEmpty
                  else if kindLabel == "have" && newFVars.size > 1 then
                    leaks := newFVars.any (fun f => f != declFVar && allOpenFVars.contains f) || true
                  let tyPP := (← ppExpr finalType).pretty
                  -- Upgraded C4: require explicit type annotation (`hasExplicit`) for safe folding (no pp.explicit explosion)
                  let isFoldable :=
                    (kindLabel == "have" || kindLabel == "suffices") &&
                    isClosed && isProp && !errHere && coupled.isEmpty && !leaks &&
                    (bodyStart < e) && isLetFun && hasExplicit
                  return ({
                    uid, kind := kindLabel, name := declName,
                    spanStart := s, spanEnd := e, bodyStart, bodyEnd := e,
                    hasExplicitType := hasExplicit, hasBindersPre,
                    isProp, isClosed, hasError := errHere,
                    coupledOpenMVars := coupled, leaksFVars := leaks,
                    foldable := isFoldable, fvarId := if declFVar.isAnonymous then "" else declFVar.toString,
                    depFVars, usedConsts,
                    explicitTypePP := tyPP, explicitTypeExp := ""
                  } : RawNodeJson)
              out := out.push res
    for c in children do
      out ← extractTacticNodes code errSpans allOpenMVars allOpenFVars ctx? c counter out
    return out

def runCoreOnEnv {α : Type} (env : Environment) (x : CoreM α) : IO (Except String α) := do
  let ctx : Core.Context := { fileName := "<worker>", fileMap := FileMap.ofString "" }
  let st : Core.State := { env }
  match ← EIO.toIO' (x.run ctx st) with
  | Except.ok (a, _) => return Except.ok a
  | Except.error e => return Except.error (← e.toMessageData.toString)

def runMetaOnEnv {α : Type} (env : Environment) (x : MetaM α) : IO (Except String α) :=
  runCoreOnEnv env (x.run' {})

structure CmdRecord where
  cmdStx      : Syntax
  mainConst   : Name
  allNewConst : Array Name
  spanStart   : Nat
  spanEnd     : Nat
  trees       : PersistentArray InfoTree
  envAfter    : Environment

def processRequest (baseEnv : Environment) (line : String) : IO Json := do
  let req ← match Json.parse line with
    | Except.ok j => pure j
    | Except.error err => return Json.mkObj [("ok", Json.bool false), ("error", Json.str s!"json_parse:{err}")]
  let reqId := (req.getObjValAs? String "id").toOption.getD "req"
  let mode := (req.getObjValAs? String "mode").toOption.getD "extract_dag"
  let code := (req.getObjValAs? String "code").toOption.getD ""
  let targetDecl := (req.getObjValAs? String "target_decl").toOption.getD ""
  let t0 ← IO.monoNanosNow
  let masked ← match maskValidImports baseEnv code with
    | Except.ok m => pure m
    | Except.error err =>
      let t1 ← IO.monoNanosNow
      return Json.mkObj [
        ("id", Json.str reqId), ("ok", Json.bool false), ("verified", Json.bool false),
        ("error", Json.str err), ("elapsed_ms", Json.num (((t1 - t0) / 1000000 : Nat)))
      ]
  let ictx := Parser.mkInputContext masked "<worker>"
  let opts : Options := {}
  let mut pstate : Parser.ModuleParserState := {}
  let isVerifyMode := mode == "verify"
  let mut cmdState : Command.State := { Command.mkState baseEnv {} opts with infoState.enabled := !isVerifyMode }
  let mut cmdRecords : Array CmdRecord := #[]
  let mut reachedEnd := false
  while !reachedEnd do
    let envBefore := cmdState.env
    let prevTrees := cmdState.infoState.trees.size
    let scope := cmdState.scopes.head!
    let pmctx := { env := envBefore, options := scope.opts, currNamespace := scope.currNamespace, openDecls := scope.openDecls }
    let (cmdStx, nextPState, msgsAfterParse) := Parser.parseCommand ictx pmctx pstate cmdState.messages
    let mut nextCmdState := { cmdState with messages := msgsAfterParse }
    let cmdCtx : Command.Context := {
      cmdPos := pstate.pos, fileName := ictx.fileName, fileMap := ictx.fileMap,
      tacticCache? := none, snap? := none, cancelTk? := none
    }
    let initMsgs := nextCmdState.messages
    nextCmdState := { nextCmdState with messages := {} }
    match (← liftM <| EIO.toIO' <| (Command.elabCommandTopLevel cmdStx cmdCtx).run nextCmdState) with
    | Except.error e =>
      let msgStr ← e.toMessageData.toString
      nextCmdState := { nextCmdState with messages := initMsgs.add { fileName := ictx.fileName, pos := ictx.fileMap.toPosition pstate.pos, data := msgStr, severity := .error } }
      reachedEnd := true
    | Except.ok (_, stNew) =>
      nextCmdState := { stNew with messages := initMsgs ++ stNew.messages }
    let envAfter := nextCmdState.env
    let mut newTrees : Array InfoTree := #[]
    let ts := nextCmdState.infoState.trees
    for i in [prevTrees : ts.size] do
      newTrees := newTrees.push (ts.get! i)
    let mut newConsts : Array Name := #[]
    for (cname, _) in envAfter.constants.map₂.toList do
      if !envBefore.constants.contains cname then
        let cs := cname.toString
        if !cs.endsWith "_cstage1" && !cs.endsWith "_cstage2" && !(strContains cs "._proof_") && !(strContains cs ".match_") && !(strContains cs "._unary") then
          newConsts := newConsts.push cname
    let mainConst := newConsts[0]?.getD Name.anonymous
    let sIdx := (cmdStx.getPos? true).map (·.byteIdx) |>.getD pstate.pos.byteIdx
    let eIdx := (cmdStx.getTailPos? true).map (·.byteIdx) |>.getD nextPState.pos.byteIdx
    cmdRecords := cmdRecords.push {
      cmdStx, mainConst, allNewConst := newConsts, spanStart := sIdx, spanEnd := eIdx,
      trees := newTrees.toPArray', envAfter
    }
    pstate := nextPState
    cmdState := nextCmdState
    if Parser.isTerminalCommand cmdStx then
      reachedEnd := true

  let msgList := cmdState.messages.toList
  let mut msgJsons : Array Json := #[]
  let mut errSpans : List (Nat × Nat × Bool) := []
  let mut errors : Array String := #[]
  let mut warnings : Array String := #[]
  let mut hasSorryWarning := false
  for m in msgList do
    let mtxt ← m.data.toString
    let posByte := (ictx.fileMap.ofPosition m.pos).byteIdx
    let endByte := (m.endPos.map fun ep => (ictx.fileMap.ofPosition ep).byteIdx).getD (posByte + 1)
    let isErr := m.severity == .error
    if isErr then errors := errors.push s!"L{m.pos.line}:{m.pos.column}: {mtxt}"
    else if m.severity == .warning then
      warnings := warnings.push s!"L{m.pos.line}:{m.pos.column}: {mtxt}"
      if strContains mtxt "sorry" then hasSorryWarning := true
    errSpans := errSpans ++ [(posByte, max endByte (posByte + 1), isErr)]
    msgJsons := msgJsons.push (Json.mkObj [
      ("line", Json.num m.pos.line),
      ("col", Json.num m.pos.column),
      ("byte_start", Json.num posByte),
      ("byte_end", Json.num endByte),
      ("severity", Json.str (if isErr then "error" else if m.severity == .warning then "warning" else "info")),
      ("text", Json.str mtxt)
    ])

  let mut allAddedConsts : Array Name := #[]
  for crec in cmdRecords do
    allAddedConsts := allAddedConsts ++ crec.allNewConst
  let mut collectedAxioms : Array String := #[]
  if !isVerifyMode || errors.isEmpty then
    for cname in allAddedConsts do
      if let Except.ok axs ← runCoreOnEnv cmdState.env (Lean.collectAxioms cname) then
        for ax in axs do
          let axsStr := ax.toString
          if !collectedAxioms.contains axsStr then
            collectedAxioms := collectedAxioms.push axsStr

  if mode == "verify" then
    let hasSorryAx := collectedAxioms.contains "sorryAx"
    let hasTarget := targetDecl.isEmpty || allAddedConsts.any (fun n => n.toString == targetDecl || n.toString.endsWith ("." ++ targetDecl))
    let verified := errors.isEmpty && !hasSorryAx && !hasSorryWarning && !allAddedConsts.isEmpty && hasTarget
    let t1 ← IO.monoNanosNow
    return Json.mkObj [
      ("id", Json.str reqId),
      ("ok", Json.bool true),
      ("verified", Json.bool verified),
      ("has_errors", Json.bool (!errors.isEmpty)),
      ("has_sorry_ax", Json.bool hasSorryAx),
      ("has_sorry_warning", Json.bool hasSorryWarning),
      ("new_decls", Json.arr (allAddedConsts.map (Json.str ·.toString))),
      ("axioms", Json.arr (collectedAxioms.map Json.str)),
      ("errors", Json.arr (errors.map Json.str)),
      ("warnings", Json.arr (warnings.map Json.str)),
      ("elapsed_ms", Json.num (((t1 - t0) / 1000000 : Nat)))
    ]

  -- extract_dag mode
  let mut rawOpenGoalCtxs : Array (ContextInfo × MVarId) := #[]
  for t in cmdState.infoState.trees do
    rawOpenGoalCtxs := collectOpenGoalContexts none t rawOpenGoalCtxs

  let mut openGoals : Array OpenGoalJson := #[]
  let mut allOpenMVars : Array Name := #[]
  let mut allOpenFVars : Array Name := #[]
  let mut seenGoalNames : Array String := #[]
  for (ctx, g) in rawOpenGoalCtxs do
    let gname := g.name.toString
    if !seenGoalNames.contains gname then
      seenGoalNames := seenGoalNames.push gname
      let info ← ctx.runMetaM {} do
        g.withContext do
          let tgt ← instantiateMVars (← g.getType)
          let tgtPP := (← ppExpr tgt).pretty
          let fvars ← extractFVarList tgt
          let consts ← extractConstList tgt
          let fullMVars ← collectGoalFullMVars g
          let mut lctxFVars : Array Name := #[]
          for d? in (← getLCtx).decls do
            if let some d := d? then lctxFVars := lctxFVars.push d.fvarId.name
          let og : OpenGoalJson := {
            mvarId := gname, targetPP := tgtPP, fvars, consts,
            mvars := fullMVars.map (·.toString)
          }
          return (og, fullMVars, lctxFVars)
      openGoals := openGoals.push info.1
      allOpenMVars := allOpenMVars ++ info.2.1
      allOpenFVars := allOpenFVars ++ info.2.2

  -- Identify last declaration index so earlier helper lemmas/theorems can be marked foldable
  let mut lastDeclIdx : Nat := 0
  for idx in [0 : cmdRecords.size] do
    if let some crec := cmdRecords[idx]? then
      if !crec.mainConst.isAnonymous then
        lastDeclIdx := idx

  let counter ← IO.mkRef 0
  let mut nodes : Array RawNodeJson := #[]
  for idx in [0 : cmdRecords.size] do
    let some crec := cmdRecords[idx]? | continue
    if idx < lastDeclIdx && !crec.mainConst.isAnonymous then
      if let some cinfo := crec.envAfter.find? crec.mainConst then
        let isProp ← match ← runMetaOnEnv crec.envAfter (Meta.isProp cinfo.type) with
          | Except.ok b => pure b
          | Except.error _ => pure false
        let axs ← match ← runCoreOnEnv crec.envAfter (Lean.collectAxioms crec.mainConst) with
          | Except.ok a => pure a
          | Except.error _ => pure #[]
        let errHere := checkSpanHasError errSpans crec.spanStart crec.spanEnd
        let hasSorry := axs.any (·.toString == "sorryAx")
        let (colon?, assign?) := findHeaderTokens crec.cmdStx
        if let some (_, assignEnd) := assign? then
          let bodyStart := skipWsByte code assignEnd
          let usedConsts := match cinfo.value? with | some v => v.getUsedConstants.map (·.toString) | none => #[]
          let tyPP ← match ← runMetaOnEnv crec.envAfter (do return (← ppExpr cinfo.type).pretty) with
            | Except.ok s => pure s
            | Except.error _ => pure ""
          let nIdx ← counter.modifyGet fun c => (c, c + 1)
          let isFoldable := isProp && !errHere && !hasSorry && (bodyStart < crec.spanEnd)
          nodes := nodes.push {
            uid := s!"h{nIdx}", kind := "helper_lemma", name := crec.mainConst.toString,
            spanStart := crec.spanStart, spanEnd := crec.spanEnd,
            bodyStart, bodyEnd := crec.spanEnd,
            hasExplicitType := colon?.isSome, hasBindersPre := false,
            isProp, isClosed := !errHere && !hasSorry, hasError := errHere,
            coupledOpenMVars := #[], leaksFVars := false,
            foldable := isFoldable, fvarId := "",
            depFVars := #[], usedConsts,
            explicitTypePP := tyPP, explicitTypeExp := ""
          }
    for t in crec.trees do
      nodes ← extractTacticNodes code errSpans allOpenMVars allOpenFVars none t counter nodes

  let t1 ← IO.monoNanosNow
  return Json.mkObj [
    ("id", Json.str reqId),
    ("ok", Json.bool true),
    ("has_errors", Json.bool (!errors.isEmpty)),
    ("has_sorry_ax", Json.bool (collectedAxioms.contains "sorryAx")),
    ("axioms", Json.arr (collectedAxioms.map Json.str)),
    ("nodes", Json.arr (nodes.map nodeToJson)),
    ("open_goals", Json.arr (openGoals.map openGoalToJson)),
    ("messages", Json.arr msgJsons),
    ("elapsed_ms", Json.num (((t1 - t0) / 1000000 : Nat)))
  ]

end DynaDAGV415

unsafe def main (args : List String) : IO Unit := do
  Lean.initSearchPath (← Lean.findSysroot)
  Lean.enableInitializersExecution
  let baseEnv ← Lean.importModules #[{ module := `Mathlib }] {} 0
  if args.contains "--self-test" then
    let testCode :=
      "import Mathlib\n" ++
      "theorem t1 (a b : Nat) (ha : a > 0) : a + b > 0 := by\n" ++
      "  let x : Nat := a + 1\n" ++
      "  have h1 : a ≥ 1 := ha\n" ++
      "  have h2 := Nat.add_comm a b\n" ++
      "  sorry\n"
    let req := Lean.Json.mkObj [("id", "self1"), ("mode", "extract_dag"), ("code", testCode)]
    let out ← DynaDAGV415.processRequest baseEnv (Lean.Json.compress req)
    IO.println (Lean.Json.compress out)
    return ()
  let ready := Lean.Json.mkObj [
    ("status", Lean.Json.str "ready"),
    ("lean_version", Lean.Json.str Lean.versionString),
    ("module_count", Lean.Json.num baseEnv.header.moduleNames.size)
  ]
  IO.println (Lean.Json.compress ready)
  (← IO.getStdout).flush
  let stdin ← IO.getStdin
  let rec loop : IO Unit := do
    let line ← stdin.getLine
    if line.isEmpty then
      return ()
    let trimmed := line.trim
    if !trimmed.isEmpty then
      let out ← try
        DynaDAGV415.processRequest baseEnv trimmed
      catch e =>
        pure (Lean.Json.mkObj [("ok", Lean.Json.bool false), ("error", Lean.Json.str e.toString)])
      IO.println (Lean.Json.compress out)
      (← IO.getStdout).flush
    loop
  loop
