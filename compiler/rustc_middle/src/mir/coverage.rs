//! Metadata from source code coverage analysis and instrumentation.

use std::fmt::{self, Debug, Formatter};

use rustc_data_structures::fx::FxIndexMap;
use rustc_hir::HirId;
use rustc_index::{Idx, IndexVec};
use rustc_macros::{StableHash, TyDecodable, TyEncodable};
use rustc_span::Span;

rustc_index::newtype_index! {
    /// ID of a coverage counter. Values ascend from 0.
    ///
    /// Before MIR inlining, counter IDs are local to their enclosing function.
    /// After MIR inlining, coverage statements may have been inlined into
    /// another function, so use the statement's source-scope to find which
    /// function/instance its IDs are meaningful for.
    ///
    /// Note that LLVM handles counter IDs as `uint32_t`, so there is no need
    /// to use a larger representation on the Rust side.
    #[stable_hash]
    #[encodable]
    #[orderable]
    #[debug_format = "CounterId({})"]
    pub struct CounterId {}
}

rustc_index::newtype_index! {
    /// ID of a coverage-counter expression. Values ascend from 0.
    ///
    /// Before MIR inlining, expression IDs are local to their enclosing function.
    /// After MIR inlining, coverage statements may have been inlined into
    /// another function, so use the statement's source-scope to find which
    /// function/instance its IDs are meaningful for.
    ///
    /// Note that LLVM handles expression IDs as `uint32_t`, so there is no need
    /// to use a larger representation on the Rust side.
    #[stable_hash]
    #[encodable]
    #[orderable]
    #[debug_format = "ExpressionId({})"]
    pub struct ExpressionId {}
}

/// Enum that can hold a constant zero value, the ID of an physical coverage
/// counter, or the ID of a coverage-counter expression.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
#[derive(TyEncodable, TyDecodable, Hash, StableHash)]
pub enum CovTerm {
    Zero,
    Counter(CounterId),
    Expression(ExpressionId),
}

impl Debug for CovTerm {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Zero => write!(f, "Zero"),
            Self::Counter(id) => f.debug_tuple("Counter").field(&id.as_u32()).finish(),
            Self::Expression(id) => f.debug_tuple("Expression").field(&id.as_u32()).finish(),
        }
    }
}

/// The specific relationship between [`CoverageKind::Point`] and its [`HirId`].
#[derive(Clone, Copy, Debug, PartialEq, TyEncodable, TyDecodable, StableHash)]
pub enum PointKind {
    /// Inserted just before evaluating an expression.
    Expr,

    /// Inserted when a one-sided `if` expression generates its synthetic `else {}`.
    /// The absent `else` has no node, so [`HirId`] is the `if` expression.
    ImplicitElse,

    /// Inserted at the end of a function's body. [`HirId`] is the function itself.
    FunctionEnd,

    /// Inserted into the true-outcome and false-outcome blocks after branching on
    /// a boolean condition or a fallible `let`.
    ///
    /// [`HirId`] is one of:
    /// - The boolean expression being tested
    /// - The initializer expression (RHS) of a fallible `let`
    BranchOutcome { outcome: bool },

    /// FIXME: Document
    MCDCConditionOutcome { outcome: bool },
    /// FIXME: Document
    MCDCDecisionOutcome { outcome: bool },
}

#[derive(Clone, PartialEq, TyEncodable, TyDecodable, StableHash)]
pub enum CoverageKind {
    /// Associates a HIR node (such as an expression) with a particular point in
    /// MIR control-flow. The relationship between the node and the point is
    /// indicated by [`PointKind`]. Injected during MIR building.
    Point { point_kind: PointKind, hir_id: HirId },

    /// Marks its enclosing basic block with the ID of the coverage graph node
    /// that it was part of during the `InstrumentCoverage` MIR pass.
    ///
    /// During codegen, this might be lowered to `llvm.instrprof.increment` or
    /// to a no-op, depending on the outcome of counter-creation.
    VirtualCounter { bcb: BasicCoverageBlock },

    /// Marks a point in MIR where a condition was evaluated and we increment the
    /// MC/DC temp variable to build the test vector.
    MCDCTmpIdxUpdate {
        /// Number by which to increment the temporary.
        incr: u32,

        /// Index of the temporary to increment in the stack of temporaries.
        /// (Needed for nested decisions)
        decision_depth: u16,
    },

    /// Marks a point in MIR where we want to register a test vector after evaluating
    /// a decision.
    ///
    /// Eventually lowered to `llvm.instrprof.mcdc.tvbitmap.update` in LLVM IR.
    MCDCTestVectorBitmapUpdate { bitmap_idx: u32, decision_depth: u16 },
}

impl Debug for CoverageKind {
    fn fmt(&self, fmt: &mut Formatter<'_>) -> fmt::Result {
        match self {
            CoverageKind::Point { point_kind, hir_id } => {
                write!(fmt, "Point({point_kind:?}, {hir_id:?}")
            }
            CoverageKind::VirtualCounter { bcb } => write!(fmt, "VirtualCounter({bcb:?})"),
            CoverageKind::MCDCTmpIdxUpdate { incr, decision_depth } => {
                write!(fmt, "mcdc::TmpIdxUpdate(incr={incr}, depth={decision_depth})")
            }
            CoverageKind::MCDCTestVectorBitmapUpdate { bitmap_idx, decision_depth } => {
                write!(fmt, "mcdc::TestVectorBitmapUpdate({bitmap_idx}, depth={decision_depth})")
            }
        }
    }
}

impl CoverageKind {
    /// Returns true if this kind of coverage statement is a marker inserted during
    /// MIR building, for use by analysis in the `InstrumentCoverage` pass, and is
    /// no longer needed after that pass.
    pub fn is_removed_after_analysis(&self) -> bool {
        match self {
            CoverageKind::Point { .. } => true,
            CoverageKind::VirtualCounter { .. } => false,

            // MCDC coverage statements are passed to codegen
            CoverageKind::MCDCTmpIdxUpdate { .. }
            | CoverageKind::MCDCTestVectorBitmapUpdate { .. } => false,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, StableHash)]
#[derive(TyEncodable, TyDecodable)]
pub enum Op {
    Subtract,
    Add,
}

impl Op {
    pub fn is_add(&self) -> bool {
        matches!(self, Self::Add)
    }

    pub fn is_subtract(&self) -> bool {
        matches!(self, Self::Subtract)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[derive(TyEncodable, TyDecodable, Hash, StableHash)]
pub struct Expression {
    pub lhs: CovTerm,
    pub op: Op,
    pub rhs: CovTerm,
}

#[derive(Clone, Debug)]
#[derive(TyEncodable, TyDecodable, Hash, StableHash)]
pub enum MappingKind {
    /// Associates a normal region of code with a counter/expression/zero.
    Code { bcb: BasicCoverageBlock },
    /// Associates a branch region with separate counters for true and false.
    Branch { true_bcb: BasicCoverageBlock, false_bcb: BasicCoverageBlock },
    /// Associates a condition region to a decision graph node and its true
    /// and false outcomes.
    MCDCCondition {
        true_bcb: BasicCoverageBlock,
        false_bcb: BasicCoverageBlock,
        mcdc_mappings: mcdc::ConditionNode,
    },
    /// Associate a decision region with its index in the entire MC/DC bitmap,
    /// and its number of conditions,
    MCDCDecision { bitmap_idx: u32, num_conditions: u16 },
}

#[derive(Clone, Debug)]
#[derive(TyEncodable, TyDecodable, Hash, StableHash)]
pub struct Mapping {
    pub kind: MappingKind,
    pub span: Span,
}

/// Coverage information for a function, collected during the `InstrumentCoverage`
/// MIR pass and stored in the `mir::Body` for later use by coverage codegen.
#[derive(Clone, Debug)]
#[derive(TyEncodable, TyDecodable, Hash, StableHash)]
pub struct CoverageMirInfo {
    pub function_source_hash: u64,

    /// Used in conjunction with `priority_list` to create physical counters
    /// and counter expressions, after MIR optimizations.
    pub node_flow_data: NodeFlowData<BasicCoverageBlock>,
    pub priority_list: Vec<BasicCoverageBlock>,

    pub mappings: Vec<Mapping>,
    pub mcdc_info: Option<mcdc::MIRInfo>,
}

/// Coverage information for a function, collected in advance at the THIR/MIR
/// boundary during MIR building, and attached to the corresponding `mir::Body`.
///
/// This side-data is "early" in that it must be collected prior to the main
/// instrumentation step, in contrast to the main [`CoverageMirInfo`] produced
/// by instrumentation itself.
///
/// Used by the `InstrumentCoverage` MIR pass.
#[derive(Clone, Debug)]
#[derive(TyEncodable, TyDecodable, Hash, StableHash)]
pub struct CoverageEarlyInfo {
    pub mcdc_info: Option<mcdc::EarlyInfo>,
}

pub mod mcdc {

    /// Information required for MC/DC codegen.
    #[derive(Debug, Clone)]
    #[derive(TyEncodable, TyDecodable, Hash, StableHash)]
    pub struct MIRInfo {
        /// Total number of test vector across all decisions in the function.
        pub bitmap_size: usize,

        /// Number of temporaries required in the function
        /// to handle nested decisions.
        pub num_temporaries: u16,
    }

    use rustc_hir::HirId;
    use rustc_macros::{StableHash, TyDecodable, TyEncodable};

    #[derive(Debug, Clone, Copy)]
    #[derive(TyEncodable, TyDecodable, Hash, StableHash)]
    pub struct MarkerId {
        pub hir_id: HirId,
        pub outcome: bool,
    }

    #[derive(Debug, Clone)]
    #[derive(TyEncodable, TyDecodable, Hash, StableHash)]
    pub struct EarlyInfo {
        pub decisions: Vec<Decision>,
    }

    /// Built from THIR during MIR lowering. Keeps track of a lowered boolean
    /// expression.
    #[derive(Debug, Clone)]
    #[derive(TyEncodable, TyDecodable, Hash, StableHash)]
    pub struct Decision {
        pub hir_id: HirId,
        pub decision_depth: u16,
        pub num_conditions: usize,
        pub end_markers: Vec<MarkerId>,
        pub conditions: Vec<Condition>,
    }

    #[derive(Debug, Clone)]
    #[derive(TyEncodable, TyDecodable, Hash, StableHash)]
    pub struct Condition {
        pub condition_node: ConditionNode,
        pub hir_id: HirId,
    }

    rustc_index::newtype_index! {
        /// Indexes a specific condition within a decision.
        ///
        /// LLVM accepts at most 32767 conditions within a decision,
        /// thus making the maximum valid index 32766.
        #[stable_hash]
        #[encodable]
        #[orderable]
        #[max=32_766]
        #[debug_format = "Condition({})"]
        pub struct ConditionId {}
    }

    impl ConditionId {
        pub const START: Self = Self::from_u32(0);
        pub const MAX_AS_USIZE: usize = Self::MAX.as_usize();
        pub const MAX_NUM_CONDITIONS: usize = Self::MAX_AS_USIZE + 1;
    }

    /// Node of the BDD (Binary Decision Diagram) of a decision.
    /// Required for building MC/DC mappings.
    #[derive(Debug, Clone, Copy)]
    #[derive(TyEncodable, TyDecodable, Hash, StableHash)]
    pub struct ConditionNode {
        pub id: ConditionId,
        pub true_id: Option<ConditionId>,
        pub false_id: Option<ConditionId>,
    }
}

/// Contains information needed during codegen, obtained by inspecting the
/// function's MIR after MIR optimizations.
///
/// Returned by the [`coverage_codegen_info`](crate::ty::TyCtxt::coverage_codegen_info) query.
#[derive(Clone, TyEncodable, TyDecodable, Debug, StableHash)]
pub struct CoverageCodegenInfo {
    pub num_counters: u32,
    pub phys_counter_for_node: FxIndexMap<BasicCoverageBlock, CounterId>,
    pub term_for_bcb: IndexVec<BasicCoverageBlock, Option<CovTerm>>,
    pub expressions: IndexVec<ExpressionId, Expression>,
}

rustc_index::newtype_index! {
    /// During the `InstrumentCoverage` MIR pass, a BCB is a node in the
    /// "coverage graph", which is a refinement of the MIR control-flow graph
    /// that merges or omits some blocks that aren't relevant to coverage.
    ///
    /// After that pass is complete, the coverage graph no longer exists, so a
    /// BCB is effectively an opaque ID.
    #[stable_hash]
    #[encodable]
    #[orderable]
    #[debug_format = "bcb{}"]
    pub struct BasicCoverageBlock {
        const START_BCB = 0;
    }
}

/// Data representing a view of some underlying graph, in which each node's
/// successors have been merged into a single "supernode".
///
/// The resulting supernodes have no obvious meaning on their own.
/// However, merging successor nodes means that a node's out-edges can all
/// be combined into a single out-edge, whose flow is the same as the flow
/// (execution count) of its corresponding node in the original graph.
///
/// With all node flows now in the original graph now represented as edge flows
/// in the merged graph, it becomes possible to analyze the original node flows
/// using techniques for analyzing edge flows.
#[derive(Clone, Debug)]
#[derive(TyEncodable, TyDecodable, Hash, StableHash)]
pub struct NodeFlowData<Node: Idx> {
    /// Maps each node to the supernode that contains it, indicated by some
    /// arbitrary "root" node that is part of that supernode.
    pub supernodes: IndexVec<Node, Node>,
    /// For each node, stores the single supernode that all of its successors
    /// have been merged into.
    ///
    /// (Note that each node in a supernode can potentially have a _different_
    /// successor supernode from its peers.)
    pub succ_supernodes: IndexVec<Node, Node>,
}
