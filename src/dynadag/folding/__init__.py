"""Soundness-preserving Lean 4 InfoTree Proof-DAG text folding and baselines (v32)."""

from .infotree_client import PersistentLeanInfoTreeWorker
from .prop_dag_folder import (
    FoldPatch,
    FoldResult,
    FoldTier,
    SoundPropDAGFolder,
    StubFormat,
    strip_lean_comments_lexer,
)
from .context_manager import (
    FOLDED_STUB_NOTE,
    AdaptiveGraphContextManager,
    ContextBuildResult,
    build_repair_history_block,
    count_tokens,
    extract_partial_prefix,
    format_full_repair_history_block,
    format_prefill_prompt,
)
from .baselines import (
    ApolloSublemmaIsolationBaseline,
    DSPHaveSorryExtractionBaseline,
    ErrorOnlyPruningBaseline,
    FullContextBaseline,
    SlidingWindowRecentBaseline,
    StripCommentsBaseline,
    SublemmaIsolationBaseline,
    SyntacticG1G2FixedBaseline,
)

__all__ = [
    "PersistentLeanInfoTreeWorker",
    "FoldPatch",
    "FoldResult",
    "FoldTier",
    "StubFormat",
    "SoundPropDAGFolder",
    "strip_lean_comments_lexer",
    "FOLDED_STUB_NOTE",
    "AdaptiveGraphContextManager",
    "ContextBuildResult",
    "build_repair_history_block",
    "count_tokens",
    "extract_partial_prefix",
    "format_full_repair_history_block",
    "format_prefill_prompt",
    "FullContextBaseline",
    "StripCommentsBaseline",
    "ErrorOnlyPruningBaseline",
    "SlidingWindowRecentBaseline",
    "SyntacticG1G2FixedBaseline",
    "SublemmaIsolationBaseline",
    "ApolloSublemmaIsolationBaseline",
    "DSPHaveSorryExtractionBaseline",
]
