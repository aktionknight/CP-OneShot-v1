"""Use the current ML pipeline through the SO-ARM100 Python contract."""

from __future__ import annotations

if __package__:
    from .contracts import DecisionResult, GraspCandidate, ParsedTask, SceneInput
else:
    from contracts import DecisionResult, GraspCandidate, ParsedTask, SceneInput

from ml_pipeline.contracts import ParsedTask as PipelineTask, SceneInput as PipelineScene
from ml_pipeline.robot_pipeline import DecisionConfig, RobotPipeline


def run(scene: SceneInput, task: ParsedTask, T_base_cam=None, threshold=None,
        alpha=0.5, beta=0.5) -> DecisionResult:
    """Return a robot decision for a pre-parsed pick and an aligned RGB-D frame.

    Supply a measured threshold for the current model recipe to enable acceptance.
    An explicit transform takes precedence over the one carried by the scene.
    """
    transform = T_base_cam if T_base_cam is not None else scene.T_base_cam
    if transform is None:
        return DecisionResult(False, "no hand-eye calibration available")
    observation = PipelineScene(task.raw, scene.rgb, scene.depth, scene.K, scene.dist,
                                transform, stamp=scene.stamp)
    parsed = PipelineTask(task.raw, task.target_object, target_part=task.target_part,
                          avoid_part=getattr(task, "avoid_part", None), constraints=task.constraints)
    decision, diagnostics = RobotPipeline().run(observation, DecisionConfig(alpha, beta, threshold),
                                                task=parsed)
    ranked = [
        GraspCandidate(
            candidate.position_base, candidate.approach_base, candidate.width_m, candidate.roll_rad,
            candidate.g_geometric, candidate.g_semantic, candidate.score, source="side-sampler",
        )
        for candidate in diagnostics.ranked
    ]
    return DecisionResult(decision.accepted, decision.reason, ranked[0] if ranked else None,
                          ranked, decision.n_candidates_raw, decision.n_candidates_feasible,
                          decision.confidence)
