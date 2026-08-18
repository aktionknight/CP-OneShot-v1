# Commit Audits Rule

Whenever you make a commit or are involved in making a commit, you MUST perform an audit by creating or updating a markdown file in the `markdowns/commit audits/` directory.

The audit file should contain:
- The latest commit hash or a clear identifier of the commit.
- A summary of the changes made.
- The context and reasoning for the commit.
- The current project status after the commit, considering any broader context found in the `markdowns/` directory.

This ensures a continuous log of project progress and decisions is maintained alongside the codebase.

## Automatic Hook

A `post-commit` hook exists at `.git/hooks/post-commit` that **automatically generates** a basic commit context markdown (with metadata, diff stats, and code diffs) in `markdowns/commit audits/` after every manual commit. This hook will not overwrite existing audit files — if one already exists for that commit, it appends a counter suffix.

When the agent is involved in a commit, the agent should still create a **detailed** audit (with architectural reasoning, design decisions, and project status analysis) which provides richer context than the auto-generated hook output.
