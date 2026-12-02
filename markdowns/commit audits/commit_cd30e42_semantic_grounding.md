# Commit audit for semantic grounding

Base commit `cd30e42`. Intended scope includes the robot inference path, part-prompt contract, Gemini verifier, regression tests and this audit.

The user asked to implement the highest-priority fixes from the project review. This increment addresses semantic target selection and explicit grasp-part compliance. The primary agent integrated the implementation and tests after consulting a read-only explorer. The final auditor independently inspected the changes and had no implementation role.

| Objective | Acceptance check | Observed evidence | Result |
|---|---|---|---|
| Preserve valid target candidates | Validate boxes and confidence, clip to image bounds and suppress near duplicates before keeping three candidates | The shortlist rejects malformed, nonfinite and degenerate entries. A regression puts three malformed entries and a duplicate ahead of verification and confirms that one valid box survives. | Pass |
| Permit abstention with a singleton | A single valid candidate reaches the configured verifier and its negative result rejects the decision | The pipeline calls the verifier with one candidate, and the Gemini implementation has no singleton shortcut. A regression checks the rejection result using an injected verifier. | Pass |
| Ground required and forbidden object parts | Localize explicit parts within the selected object and require both projected endpoints to satisfy part masks and aligned depth before scoring, even at zero semantic weight | The part stage queries detection and segmentation, rejects outside-parent or full-parent masks, and checks both projected endpoints against depth and required or forbidden membership. The avoid-only test exercises rejection at zero semantic weight and rejects a full-object segmentation response. The required-contact predicate was verified by code inspection. | Pass |
| Remove misleading default contrasts | Generate positive and negative prompts independently and skip the absent embedding | The contract returns a prompt only for an explicit side of the preference. The revised ranking test records the single target-part prompt and checks score ordering. | Pass |
| Keep calibration tied to the inference recipe | Calibrations built for the previous recipe must fail the existing exact recipe comparison | The recipe adds a grounding revision, which participates in the existing equality guard in the CLI. | Pass |

Overall verdict **Pass for the scoped semantic-grounding increment**. Independent `python -B -m pytest -q` returned 14 passed. Scoped `git diff --check` reported no whitespace errors and emitted line-ending conversion notices. The final review caught a full-parent mask accepted after cropping, which the implementation now checks before cropping.

The project remains at inference and no-motion preflight. Part localization uses learned proposals, and jaw endpoints are nominal projections derived from candidate geometry. Real-model localization accuracy, hardware contacts, first-pick success, explicit 3D relation evaluation and trajectory compliance remain unverified. Some pre-existing runtime modules are untracked, so verification applies to the current working tree and clean-checkout execution remains unverified.
