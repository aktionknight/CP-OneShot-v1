# One-shot pick roadmap audit

Base commit `5c0dda5`. The candidate adds the research roadmap under `markdowns/` and this audit. The primary author handled the single cohesive document directly. A separate reviewer compared the finished document with the prompt, working tree, poster and published project-page evidence.

| Objective | Acceptance check | Observed evidence | Result |
|---|---|---|---|
| Produce a new recommendation list | Find a new Markdown file in the requested folder with prioritized actions | `one-shot-pick-roadmap.md` contains six numbered experiments | Pass |
| Explain architecture and flaws | Trace input to execution boundary and identify measurable failure modes | Highest-confidence box selection, mask reconstruction, base-frame proposals, semantic fusion and no-motion IK agree with the pipeline and preflight reader. The red-mug log records 0.864 confidence and 0.646 top score. | Pass |
| Use the poster and online baselines | Check poster values and inspect research evidence for each comparison | The six historical figures match the image. The GraspNet, SayCan, VoxPoser and ECoT project pages support the cited methods and figures. Each comparison maps to a local experiment. | Pass |
| Propose scoring, accuracy and orchestration improvements | Find baselines, labels, evaluation splits, physical outcome criteria and an agentic comparison | The roadmap specifies geometry and fusion controls, calibrated probabilities, held-out scenes, verified first lifts, structured grounded predictions and a bounded verifier. | Pass |

**Overall verdict: Pass.** The working-tree ROS integration supports camera capture and decision handoff. Motion execution and physical success measurement remain experimental work. Several local reference files are pre-existing untracked inputs available in this workspace. No hardware trials or model benchmarks were run for this documentation change. The underlying trials behind the poster remain unavailable.
