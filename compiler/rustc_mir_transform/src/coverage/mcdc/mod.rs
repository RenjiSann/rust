//! MC/DC instrumentation enables MC/DC coverage to be performed on the
//! program. That is, for each "decision" (a boolean expression with at least
//! one logical operator), ensure that each "condition" (single operands of
//! the expression) is independently proven to have an effect on the outcome of
//! the decision. To do that, we need to :
//! 1. Detect decisions and their conditions in the AST (THIR).
//!
//! 2. Instrument the BDD (Binary Decision Diagram) (subset of MIR
//!     corresponding to the decision). The goal of this step is to make sure
//!     that upon finishing the evaluation of a decision, the program saves a
//!     trace of the test vector (i.e. the set of input values) that was just
//!     given. There are 3 requirements to do this:
//!     - Allocate a temporary variable during the evaluation of the
//!         decision, which should represent the current test vector being
//!         evaluated.
//!     - Upon ending a decision, save the aforementioned temporary variable
//!         somehow, so we know this input was exercised.
//!     - When evaluating a condition within the decision, update the
//!         aforementioned temporary variable to keep track of this specific
//!         condition evaluation.
//!     *Note* that it is necessary that all possible test vectors produce a
//!     unique value.
//!
//! 3. Adapt the codegen. Once all the processing is done pass all the data
//!     the backend needs to generate MC/DC entries.
//!     For LLVM, that includes providing it with "mappings", that are needed
//!     by the instrumentation backend, so the post-execution script can map
//!     back the coverage data to actual places in the source code, and calls
//!     to the `llvm.instrprof.mcdc.tvbitmapupdate` intrinsic were decisions
//!     end.
//!
//! The implementation is detailed below :
//!
//! 1. Detection of boolean decisions and conditions. This phase happens in
//!     `rustc_mir_build::builder::coverageinfo::mcdc` and it does 2 things.
//!     First, it detects boolean expressions, keeps a representation of all of
//!     them ([`rustc_middle::mir::coverage::mcdc::DecisionSpan`] and
//!     [`rustc_middle::mir::coverage::mcdc::ConditionSpan`]) along with the
//!     corresponding spans in the source code, and stores it in
//!     [`rustc_middle::mir::coverage::CoverageInfoHi`].
//!     Additionally, it alters the MIR building and inserts [`BlockMarkerId`]s
//!     to keep track of which basic blocks are generated from this decisions.
//!
//! 2. Instrumentation of MIR. This phase happens mostly in this module.
//!     First, [`extract_mcdc_mappings`] processes
//!     [`rustc_middle::mir::coverage::mcdc::DecisionSpan`]s and
//!     [`rustc_middle::mir::coverage::mcdc::ConditionSpan`]s to create
//!     "meta-mappings", which are essentially the structures we will give to
//!     LLVM but with some extra data we cannot get rid of just yet.
//!     [`extract_mcdc_mappings`] is also responsible for computing the index
//!     increment values of each condition outcome via
//!     [`calc_test_vectors_index`].
//!     > **Warning**: [`calc_test_vectors_index`] reimplements an algorithm
//!         from LLVM and should be kept synced with it, otherwise, test
//!         vectors may be wrongly indexed between compilation and LLVM
//!         reporting.
//!
//!     Once index increments are computed, we inject
//!     [`CoverageKind`]`::TmpIdxUpdate` and
//!     [`CoverageKind`]`::TvBitmapUpdate` instructions in MIR, and generate
//!     the [`Mapping`]s we'll be passing to LLVM.
//!
//! 3. Codegen. Happens in `rustc_codegen_ssa` and `rustc_codegen_llvm`.
//!     At this step, `CoverageInfoBuilderMethods::init_coverage` generates
//!     the required temporary variables, and
//!     `CoverageInfoBuilderMethods::add_coverage` is then responsible for
//!     translating the [`CoverageKind`] statements from MIR into their
//!     corresponding LLVM instruction.
//!

use std::collections::BTreeSet;

use itertools::Itertools;
use rustc_middle::mir;
use rustc_middle::mir::coverage::mcdc::{ConditionNode, MIRInfo};
use rustc_middle::mir::coverage::{BasicCoverageBlock, CoverageKind, Mapping, MappingKind};
use rustc_span::{ExpnKind, Span};

use crate::coverage::expansion::{ExpnNode, ExpnTree};
use crate::coverage::graph::CoverageGraph;
use crate::coverage::hir_info::ExtractedHirInfo;
use crate::coverage::inject_statement;
use crate::coverage::mcdc::bdd::calc_test_vectors_index;

mod bdd;
mod spans;

pub(crate) use spans::{MCDCDecisionSpan, extract_mcdc_spans};

/// MC/DC Condition Mapping with extra data to compute `num_test_vectors`.
#[derive(Debug)]
pub(crate) struct MIRConditionInfo {
    // 1. Passed from early coverage info
    condition_node: ConditionNode,

    // 2. Computed at MIR markers extraction
    span: Span,
    true_bcb: BasicCoverageBlock,
    false_bcb: BasicCoverageBlock,

    // 3. Computed at test vectors calculation
    /// Offset added to test vector idx if this branch is evaluated to true.
    true_incr: usize,
    /// Offset added to test vector idx if this branch is evaluated to false.
    false_incr: usize,
}

impl From<&spans::MCDCConditionSpan> for MIRConditionInfo {
    fn from(value: &spans::MCDCConditionSpan) -> Self {
        Self {
            condition_node: value.condition_node.clone(),
            span: value.span,
            true_bcb: value.true_bcb,
            false_bcb: value.false_bcb,
            true_incr: usize::MAX,
            false_incr: usize::MAX,
        }
    }
}

impl From<&MIRConditionInfo> for Mapping {
    fn from(
        MIRConditionInfo { span, condition_node, true_bcb, false_bcb, .. }: &MIRConditionInfo,
    ) -> Self {
        Self {
            kind: MappingKind::MCDCCondition {
                true_bcb: *true_bcb,
                false_bcb: *false_bcb,
                mcdc_mappings: condition_node.clone(),
            },
            span: *span,
        }
    }
}

/// Holds all the information about an MC/DC decision mapping.
/// Later transformed into a regular LLVM-equivalent mapping.
#[derive(Debug)]
pub(crate) struct MIRDecisionInfo {
    // 1. Passed from early coverage info
    pub(crate) decision_depth: u16,
    pub(crate) num_conditions: u16,

    // 2. Computed at MIR markers extraction
    pub(crate) span: Span,
    /// Output basic blocks where the executed test vector should be saved.
    pub(crate) end_bcbs: BTreeSet<BasicCoverageBlock>,
    /// STARTING index of the decision in the function's MCDC bitmap.
    pub(crate) conditions_info: Vec<MIRConditionInfo>,

    // 3. Computed at test vectors calculation
    pub(crate) bitmap_idx: u32,
    pub(crate) num_tv: usize,
}

impl From<&MIRDecisionInfo> for Mapping {
    fn from(
        MIRDecisionInfo { span, bitmap_idx, num_conditions, num_tv, .. }: &MIRDecisionInfo,
    ) -> Self {
        // LLVM expects the ENDING bitmap index.
        let bitmap_idx = bitmap_idx + *num_tv as u32;
        Self {
            kind: MappingKind::MCDCDecision { bitmap_idx, num_conditions: *num_conditions },
            span: *span,
        }
    }
}

#[derive(Default)]
struct BitmapIndexGen {
    idx: usize,
}

impl BitmapIndexGen {
    #[inline(always)]
    fn next(&mut self, num_tv: usize) -> Option<usize> {
        let ret = self.idx;
        let next_idx = ret + num_tv;

        if next_idx < MCDC_MAX_BITMAP_SIZE {
            self.idx = next_idx;
            Some(ret)
        } else {
            None
        }
    }

    /// Returns the total number of bytes needed to accommodate for all the test
    /// vectors of the function.
    #[inline(always)]
    fn total(self) -> usize {
        self.idx
    }
}

// LLVM uses `i32` to index the bitmap. Thus `i32::MAX` is the hard limit for
// number of all test vectors in a function.
const MCDC_MAX_BITMAP_SIZE: usize = i32::MAX as _;

pub(crate) fn inject_mcdc_statements(
    mir_body: &mut mir::Body<'_>,
    graph: &CoverageGraph,
    mappings: &Vec<MIRDecisionInfo>,
) {
    for &MIRDecisionInfo {
        decision_depth, ref end_bcbs, ref conditions_info, bitmap_idx, ..
    } in mappings
    {
        // Insert llvm.instrprof.mcdc.tvbitmap.update values.
        for bcb in end_bcbs {
            let leader_bb = graph[*bcb].leader_bb();
            inject_statement(
                mir_body,
                CoverageKind::MCDCTestVectorBitmapUpdate { bitmap_idx, decision_depth },
                leader_bb,
            );
        }

        // Insert temporary variable updates for each visited condition.
        let tmp_indexes_increments = conditions_info.iter().flat_map(
            |MIRConditionInfo { true_bcb, false_bcb, true_incr, false_incr, .. }| {
                [(true_bcb, true_incr), (false_bcb, false_incr)]
            },
        );

        for (&bcb, &incr) in tmp_indexes_increments {
            let leader_bb = graph[bcb].leader_bb();
            inject_statement(
                mir_body,
                CoverageKind::MCDCTmpIdxUpdate { incr: incr as u32, decision_depth },
                leader_bb,
            );
        }
    }
}

pub(crate) fn extract_mcdc_metadata(
    hir_info: &ExtractedHirInfo,
    expn_tree: &ExpnTree,
) -> Option<(Vec<MIRDecisionInfo>, MIRInfo)> {
    // For now, ignore any branch span that was introduced by
    // expansion. This makes things like assert macros less noisy.
    let Some(node @ ExpnNode { expn_kind: ExpnKind::Root, .. }) =
        expn_tree.get(hir_info.body_span.ctxt())
    else {
        return None;
    };

    let mut decisions = vec![];
    let mut bitmap_idx_gen = BitmapIndexGen::default();

    let mut max_depth = 0;

    for decision in &node.mcdc_spans {
        let mut meta_conditions = decision.condition_spans.iter().map_into().collect();
        let num_tv = calc_test_vectors_index(&mut meta_conditions);

        let Some(bitmap_idx) = bitmap_idx_gen.next(num_tv) else {
            tracing::debug!("Exceeded test vector limit");
            return None;
        };

        max_depth = max_depth.max(decision.decision_depth);

        decisions.push(MIRDecisionInfo {
            decision_depth: decision.decision_depth,
            num_conditions: decision.num_conditions,
            span: decision.span,
            end_bcbs: decision.end_bcbs.clone(),
            conditions_info: meta_conditions,
            bitmap_idx: bitmap_idx as _,
            num_tv,
        });
    }

    let extra_info = MIRInfo {
        bitmap_size: bitmap_idx_gen.total(),
        num_temporaries: max_depth.saturating_add(1),
    };

    Some((decisions, extra_info))
}
