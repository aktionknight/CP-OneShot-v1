# Coding delegation and commit audit workflow

The proposed commit is `Add coding delegation and commit audit workflow`, based on `80fec24`. Its `Audit-File` trailer identifies this Markdown. The audit covers the root workflow and this audit file.

## Prompt and verification

The user asked for a standing coding rule under which the master agent decides whether to delegate, a separate audit agent checks the results against the initial prompt and writes a Markdown audit for each commit, and the master commits when all requested tasks are complete.

| Objective | Acceptance check | Evidence | Result |
| --- | --- | --- | --- |
| Apply a standing rule to coding work | A root instruction applies to future repository changes and assigns a master agent | The opening of [AGENTS.md](../../AGENTS.md) defines the trigger and assigns delivery and the commit to the primary agent | Pass |
| Decide when to delegate and spawn workers | The rule requires an explicit delegation decision and defines what each worker receives | The Assign work section covers independent scope, acceptance checks and file ownership and records the decision for small or tightly coupled tasks | Pass |
| Audit final output independently | The reviewer receives the initial prompt and evidence, then records a check and result for each objective | The Audit and commit section requires a separate reviewer who did not implement the change. This audit applies that process | Pass |
| Write Markdown for each commit | The rule requires an audit in the established folder, included in the same commit with an identifying trailer | The workflow and existing [commit audit rule](../../.agents/rules/commit_audit.md) specify the folder. This audit was created there. The workflow also covers explicitly requested multi-commit tasks | Pass |
| Commit successfully completed work | The workflow gates the commit on completed objectives and verifies its contents afterward | The rule was inspected. The candidate was uncommitted at review time, and the primary agent owns the commit and its verification | Rule passes. Commit pending |

## Delegation and project status

The primary agent wrote the small workflow directly and delegated this audit to an agent with no implementation role. The index was empty at review time. The audit covers a repository process change. The existing ML and ROS integration work is outside the commit scope.

**Verdict.** The candidate workflow meets the requested behavior as repository instructions. This run exercised independent audit delegation and Markdown creation. The primary agent must verify the resulting commit contains the workflow, this audit and the identifying trailer. No runtime tests apply to the Markdown-only change.
