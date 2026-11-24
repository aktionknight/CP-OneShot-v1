# Coding workflow

Apply this workflow to each prompt that asks you to change this repository. The primary Codex agent acts as the master agent and owns delivery and the commit.

## Assign work

1. Capture the user's original goal, requested deliverables, constraints and any later steering. Give each objective an observable completion check. Inspect the working tree and index before assigning work.
2. Decide whether implementation work can be delegated. Spawn specialist subagents for independent work with clear inputs and outputs when delegation helps. Give each worker its scope, acceptance checks and file ownership. Handle small or tightly coupled changes directly and record the delegation decision in the audit.
3. Integrate the results and run the checks appropriate to the prompt. Keep unrelated changes and other contributors' staged work out of the commit.

## Audit and commit

1. Once the candidate changes are ready, spawn a separate final audit subagent. Give it the original prompt and later steering, the intended commit scope, the diff and verification results. The auditor must have had no implementation role.
2. Have the audit subagent independently compare the final output with the prompt, check the evidence, and write the audit Markdown in `markdowns/commit audits/`. It is the sole writer of that audit. Follow the repository's [commit audit rule](.agents/rules/commit_audit.md). The audit must list each objective, its measurable acceptance check, observed evidence and a pass, fail or unverified result. Include an overall verdict, the delegation decision, the project status and any verification limits.
3. Resolve failed or unverified required objectives and have the audit subagent reassess the final diff. If subagents are unavailable, perform the audit yourself and record that limitation. An incomplete prompt remains uncommitted unless the user explicitly authorizes a partial commit.
4. When all objectives for the prompt pass, stage the task changes and the audit together and create a commit. Include an `Audit-File:` trailer in the commit message that names the audit's repository-relative path. Use a unique audit filename based on the task and base commit so the audit can be written before Git assigns the final hash. If the prompt explicitly requires multiple commits, audit each commit.
5. Verify that the resulting commit contains the agreed changes and audit. Report the commit hash, audit path and any outstanding verification limits.
