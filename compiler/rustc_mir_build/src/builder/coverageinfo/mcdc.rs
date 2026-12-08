use rustc_hir::HirId;
use rustc_middle::mir::coverage::mcdc::{
    Condition, ConditionId, ConditionNode, Decision, EarlyInfo, MarkerId,
};
use rustc_middle::mir::coverage::{CoverageKind, PointKind};
use rustc_middle::mir::{self, BasicBlock, Statement};
use rustc_middle::thir::{self, ExprKind, LogicalOp};
use rustc_span::{Span, bug};
use tracing::instrument;

use crate::builder::Builder;
use crate::diagnostics::MCDCConditionNumberExceeded;

/// This struct is responsible for tracking a visited decision, assigning
/// [`ConditionId`]s to its conditions and building its BDD (Binary Decision
/// Diagram), which are necessary for generating the MC/DC coverage mappings.
///
/// The ID assignment algorithm works by assigning an ID to the operands of the
/// root operator, and then, via consecutive calls on the sub-expressions, if
/// its a composite expression, re-assign its ID to its LHS, and assign a new
/// ID to its RHS.
///
/// Example: "x = (A && B) || (C && D) || (D && F)"
///
///  Visit Depth1:
///          (A && B) || (C && D) || (D && F)
///          ^-------LHS--------^    ^-RHS--^
///                  ID=1              ID=2
///
///  Visit LHS-Depth2:
///          (A && B) || (C && D)
///          ^-LHS--^    ^-RHS--^
///            ID=1        ID=3
///
///  Visit LHS-Depth3:
///           (A && B)
///           LHS   RHS
///           ID=1  ID=4
///
///  Visit RHS-Depth3:
///                     (C && D)
///                     LHS   RHS
///                     ID=3  ID=5
///
///  Visit RHS-Depth2:              (D && F)
///                                 LHS   RHS
///                                 ID=2  ID=6
///
///  Visit Depth1:
///          (A && B)  || (C && D)  || (D && F)
///          ID=1  ID=4   ID=3  ID=5   ID=2  ID=6
///
#[derive(Debug, Default)]
struct MCDCDecisionBuilder {
    /// The stack of [`ConditionInfo`]s representing the BDD of the decision we
    /// visited so far.
    bdd_node_stack: Vec<ConditionNode>,

    /// The decision span currently being built when visiting a decision, `None`
    /// otherwise.
    decision: Option<Decision>,
}

impl MCDCDecisionBuilder {
    /// Record new condition nodes linked by `logical_op` in the BDD.
    fn record_operator(&mut self, logical_op: LogicalOp, hir_id: HirId, decision_depth: u16) {
        let decision = self.decision.get_or_insert_with(|| Decision {
            hir_id,
            end_markers: Vec::new(),
            conditions: Vec::new(),
            num_conditions: 0,
            decision_depth,
        });

        // Top of the stack is not a leaf condition, pop it and stack both
        // sides of the `logical_op` instead.
        let parent_condition = self.bdd_node_stack.pop().unwrap_or_else(|| {
            assert_eq!(decision.num_conditions, 0, "No condition means num_conditions should be 0");
            decision.num_conditions += 1;
            ConditionNode { id: ConditionId::START, true_id: None, false_id: None }
        });

        let lhs_id = parent_condition.id;
        // Clamp the condition ID to MAX, to avoid panicking.
        // This creates an invalid struct, but further validation in
        // [`MCDCDecisionBuilder::try_finish_decision`] detects decisions with
        // too many conditions.
        let rhs_id = ConditionId::from(decision.num_conditions.min(ConditionId::MAX_AS_USIZE));
        decision.num_conditions += 1;

        // If OP is AND, RHS will be checked only if LHS is true.
        // If OP is OR, RHS will be checked only if LHS is false.
        let lhs = match logical_op {
            LogicalOp::And => ConditionNode {
                id: lhs_id,
                true_id: Some(rhs_id),
                false_id: parent_condition.false_id,
            },
            LogicalOp::Or => ConditionNode {
                id: lhs_id,
                true_id: parent_condition.true_id,
                false_id: Some(rhs_id),
            },
        };
        let rhs = ConditionNode {
            id: rhs_id,
            true_id: parent_condition.true_id,
            false_id: parent_condition.false_id,
        };

        self.bdd_node_stack.push(rhs);
        self.bdd_node_stack.push(lhs);
    }

    /// Called upon encountering a leaf condition of the boolean expression.
    ///
    /// Pop the [`ConditionInfo`] at the top of the node stack and make an
    /// [`ConditionSpan`] from it. If the stack is empty afterwards, it
    /// means the decision was completely visited, so return the decision and
    /// condition spans.
    fn record_leaf_condition(&mut self, hir_id: HirId, depth: u16) -> Option<Decision> {
        let Some(condition_node) = self.bdd_node_stack.pop() else {
            // 1-condition decision case, create a new decision on the fly.
            debug_assert!(
                self.decision.is_none(),
                "decision is malformed: existing decision with no condition"
            );

            return Some(Decision {
                hir_id,
                decision_depth: depth,
                num_conditions: 1,
                end_markers: vec![
                    MarkerId { hir_id, outcome: true },
                    MarkerId { hir_id, outcome: false },
                ],
                conditions: vec![Condition {
                    condition_node: ConditionNode {
                        id: ConditionId::START,
                        true_id: None,
                        false_id: None,
                    },
                    hir_id,
                }],
            });
        };

        let Some(decision) = self.decision.as_mut() else {
            bug!("decision should have been created by now");
        };

        // if true_id is None, it means that this condition's evaluation
        // to true will make the decision true.
        if condition_node.true_id.is_none() {
            decision.end_markers.push(MarkerId { hir_id, outcome: true });
        }
        if condition_node.false_id.is_none() {
            decision.end_markers.push(MarkerId { hir_id, outcome: false });
        }

        // The condition_info is a leaf condition, make it a branch span.
        decision.conditions.push(Condition { condition_node, hir_id });

        if self.bdd_node_stack.is_empty() {
            // There is no more condition to the decision, return the resulting spans
            self.decision.take()
        } else {
            None
        }
    }

    /// Returns true if the builder is currently building a decision.
    #[inline]
    fn is_empty(&self) -> bool {
        return self.decision.is_none();
    }
}

/// MC/DC decision builder context for a function.
///
/// Holds a stack of [`MCDCDecisionBuilder`] to account for nested decisions.
#[derive(Debug)]
pub(crate) struct MCDCInfoBuilder {
    /// Holds a stack of decision builders, to account for nested decisions.
    ///
    /// Example:
    /// ```rust,ignore (illustrative)
    /// if a && foo(b || c) {}
    /// ```
    ///
    /// Here `b || c` is a different decision nested in `a && ...`.
    /// To avoid mixing decisions, when we're building a decision and we visit
    /// a "non-trivial" node (other than parentheses, deref, etc...), we push a
    /// new builder on the stack.
    decision_builder_stack: Vec<MCDCDecisionBuilder>,

    /// The list of computed decisions so far.
    decisions: Vec<Decision>,
}

impl Default for MCDCInfoBuilder {
    fn default() -> Self {
        Self { decision_builder_stack: vec![MCDCDecisionBuilder::default()], decisions: Vec::new() }
    }
}

impl MCDCInfoBuilder {
    /// Decision depth is given as a u16 to reduce the size of the
    /// `CoverageKind`, as it is very unlikely that the depth ever reaches
    /// 2^16.
    ///
    /// Note: zero-indexed
    #[inline]
    fn decision_depth(&self) -> u16 {
        match u16::try_from(self.decision_builder_stack.len()).map(|n| n.checked_sub(1)) {
            Ok(Some(d)) => d,
            Ok(None) => bug!("Unexpected empty decision builder stack"),
            Err(e) => bug!(
                "{e}: decision depth did not fit in u16, this is likely to be an instrumentation error"
            ),
        }
    }

    #[instrument(level = "debug", skip(self), fields(depth = MCDCInfoBuilder::decision_depth(self)))]
    pub(crate) fn record_operator(&mut self, logical_op: LogicalOp, hir_id: HirId) {
        let depth = self.decision_depth();

        let Some(decision_builder) = self.decision_builder_stack.last_mut() else {
            bug!("Unexpected empty decision builder stack")
        };

        decision_builder.record_operator(logical_op, hir_id, depth);
    }

    #[instrument(level = "debug", skip(self), fields(depth = MCDCInfoBuilder::decision_depth(self)))]
    pub(crate) fn record_leaf_condition(
        &mut self,
        span: Span,
        hir_id: HirId,
    ) -> Result<(), MCDCConditionNumberExceeded> {
        let depth = self.decision_depth();

        let Some(decision_builder) = self.decision_builder_stack.last_mut() else {
            bug!("Unexpected empty decision builder stack")
        };

        match decision_builder.record_leaf_condition(hir_id, depth) {
            // Decision was completed, save it.
            Some(decision) => {
                let num_conditions = decision.conditions.len();
                assert_eq!(
                    num_conditions, decision.num_conditions,
                    "decision.num_conditions should equal conditions.len()"
                );

                match num_conditions {
                    1..=ConditionId::MAX_NUM_CONDITIONS => self.decisions.push(decision),

                    0 => bug!("decision has no condition"),

                    // LLVM does not support decisions with more conditions.
                    _ => {
                        // Upon error, decision_builder should be in a
                        // sound state for the next decision.
                        debug_assert!(decision_builder.is_empty());

                        return Err(MCDCConditionNumberExceeded {
                            // FIXME: This is only the span of the last
                            // condition, when we'd like to have the whole decision
                            span,
                            max_conditions: ConditionId::MAX_NUM_CONDITIONS,
                            num_conditions,
                        });
                    }
                }
            }
            // Decision isn't complete yet
            None => {}
        }

        Ok(())
    }

    /// Called when visiting inside a condition leaf, to correctly record
    /// nested decisions.
    #[inline]
    #[instrument(level = "debug", skip(self), fields(before = MCDCInfoBuilder::decision_depth(self)))]
    fn increment_depth(&mut self) {
        self.decision_builder_stack.push(MCDCDecisionBuilder::default());
    }

    /// Called when stepping out of condition leaf.
    #[inline]
    #[instrument(level = "debug", skip(self), fields(before = MCDCInfoBuilder::decision_depth(self)))]
    fn decrement_depth(&mut self) {
        let Some(top_builder) = self.decision_builder_stack.pop() else {
            bug!("Unexpected empty decision builder stack");
        };
        if !top_builder.is_empty() {
            bug!("Popped a decision builder with unfinished decision in it")
        }
    }

    #[inline]
    #[instrument(level = "debug")]
    pub(crate) fn into_done(self) -> EarlyInfo {
        EarlyInfo { decisions: self.decisions }
    }

    #[inline]
    #[instrument(level = "debug")]
    pub(crate) fn as_done(&self) -> EarlyInfo {
        EarlyInfo { decisions: self.decisions.clone() }
    }
}

impl<'tcx> Builder<'_, 'tcx> {
    #[inline]
    fn mcdc_builder_as_mut(&mut self) -> Option<&mut MCDCInfoBuilder> {
        self.coverage_info.as_mut().and_then(|cov_info| cov_info.mcdc_builder.as_mut())
    }

    pub(crate) fn maybe_mcdc_record_operator(&mut self, expr: &thir::Expr<'tcx>) {
        let hir_id = self.recover_hir_id_for_expr(expr);

        let ExprKind::LogicalOp { op: op @ LogicalOp::And | op @ LogicalOp::Or, lhs: _, rhs: _ } =
            expr.kind
        else {
            bug!("maybe_mcdc_record_operator must be called on logical AND or OR");
        };

        if let Some(mcdc_builder) = self.mcdc_builder_as_mut() {
            mcdc_builder.record_operator(op, hir_id);
        }
    }

    pub(crate) fn maybe_mcdc_record_condition(
        &mut self,
        expr: &thir::Expr<'tcx>,
        true_block: BasicBlock,
        false_block: BasicBlock,
    ) {
        let hir_id = self.recover_hir_id_for_expr(expr);
        let source_info = self.source_info(expr.span);

        let mut push_coverage_point = |block, point_kind| {
            self.cfg.push(
                block,
                Statement::new(
                    source_info,
                    mir::StatementKind::Coverage(CoverageKind::Point { point_kind, hir_id }),
                ),
            );
        };

        if let Some(cov_info) = self.coverage_info.as_mut()
            && let Some(mcdc_info) = cov_info.mcdc_builder.as_mut()
        {
            debug_assert!(self.tcx.sess.instrument_coverage_mcdc());

            push_coverage_point(true_block, PointKind::MCDCConditionOutcome { outcome: true });
            push_coverage_point(false_block, PointKind::MCDCConditionOutcome { outcome: false });

            if let Err(e) = mcdc_info.record_leaf_condition(source_info.span, hir_id) {
                self.tcx.dcx().emit_warn(e);
            }
        }
    }

    // If MC/DC instrumentation is enabled, push a new MC/DC decision builder
    // before calling `f(self)`, and pop it afterwards. Otherwise, simply run
    // `f(self)`.
    pub(crate) fn in_mcdc_sub_scope<T>(&mut self, mut f: impl FnMut(&mut Self) -> T) -> T {
        if let Some(mcdc_builder) = self.mcdc_builder_as_mut() {
            mcdc_builder.increment_depth();
        };

        let result = f(self);

        if let Some(mcdc_builder) = self.mcdc_builder_as_mut() {
            mcdc_builder.decrement_depth();
        };
        result
    }
}
