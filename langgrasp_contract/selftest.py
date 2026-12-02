#!/usr/bin/env python3
"""Run this first. No robot, no camera, no ML needed.

Checks the contract behaves as documented, and demonstrates the two
failure modes that are easy to miss because the pipeline keeps working.

    python3 selftest.py
"""
import sys
import numpy as np

from contracts import (SceneInput, ParsedTask, GraspCandidate, decide,
                       normalise_semantic, score_candidates, camera_to_base,
                       deproject, gripper_rad_for_width, gripper_width_for_rad,
                       grasp_preshape_rad, GRIPPER_WIDTH_MAX_M, REACH_MAX_M,
                       APPROACH_ELEVATION_MAX_DEG, CALIBRATION_ACCURACY_M)

ok = lambda m: print(f"  PASS  {m}")
fails = []
def check(cond, msg):
    if cond: ok(msg)
    else: fails.append(msg); print(f"  FAIL  {msg}")


print("\n=== 1. gripper, measured on hardware ===")
for mm in (0, 20, 45, 80, 120, 145):
    r = gripper_rad_for_width(mm/1000)
    back = gripper_width_for_rad(r)*1000
    check(abs(back-mm) < 0.5, f"{mm:>4} mm -> {r:+.3f} rad -> {back:5.1f} mm")
check(abs(gripper_rad_for_width(0.500) - gripper_rad_for_width(GRIPPER_WIDTH_MAX_M)) < 1e-9,
      "over-wide request clamps instead of extrapolating")
check(grasp_preshape_rad(0.05) > gripper_rad_for_width(0.05),
      "preshape opens wider than the object")

print("\n=== 2. platform filter rejects what the arm cannot do ===")
def cand(pos, app, w=0.04):
    return GraspCandidate(np.array(pos,float), np.array(app,float), w)
check(cand([0.20,0.0,0.10],[1,0,0]).platform_filter()[0], "reachable horizontal grasp accepted")
check(not cand([0.50,0.0,0.10],[1,0,0]).platform_filter()[0], f"beyond {REACH_MAX_M} m rejected")
check(not cand([0.03,0.0,0.10],[1,0,0]).platform_filter()[0], "inside base radius rejected")
check(not cand([0.20,0.0,0.10],[0,0,-1]).platform_filter()[0],
      f"top-down rejected (limit {APPROACH_ELEVATION_MAX_DEG} deg)")
check(not cand([0.20,0.0,0.10],[1,0,0], w=0.30).platform_filter()[0], "over-wide grasp rejected")
check(cand([0.20,0.0,0.10],[1,0,0], w=0.14).platform_filter()[0],
      "14 cm grasp ACCEPTED (would have failed against the old 0.045 guess)")

print("\n=== 3. why normalise_semantic() is mandatory ===")
geo = [0.76, 0.71, 0.66, 0.61]
clip_raw = [0.214, 0.258, 0.271, 0.226]          # realistic CLIP spread
naive = [0.5*g + 0.5*c for g, c in zip(geo, clip_raw)]
norm = normalise_semantic(clip_raw)
fixed = [0.5*g + 0.5*s for g, s in zip(geo, norm)]
print(f"   {'cand':<6}{'geom':>7}{'clip_raw':>10}{'naive':>9}{'normed':>9}{'fixed':>8}")
for i,(g,c,n,s,f) in enumerate(zip(geo, clip_raw, naive, norm, fixed)):
    print(f"   {i:<6}{g:>7.3f}{c:>10.3f}{n:>9.3f}{s:>9.3f}{f:>8.3f}")
check(int(np.argmax(naive)) == 0, "WITHOUT normalisation the geometric best always wins")
check(int(np.argmax(fixed)) == 2, "WITH normalisation the semantic choice wins (cand 2)")
print("   -> raw CLIP cannot move the argmax; the language is silently ignored")

print("\n=== 4. confidence gate ===")
cs = [cand([0.20,0.0,0.10],[1,0,0]) for _ in range(3)]
for c,g,s in zip(cs, [0.9,0.5,0.3], [0.9,0.5,0.3]):
    c.geometric_score, c.semantic_score = g, s
check(decide(cs, threshold=0.5).execute, "confident set accepted")
check(not decide(cs, threshold=0.95).execute, "weak set refused rather than guessed")
check(not decide([], threshold=0.5).execute, "empty candidate set refused")
check(decide(cs, threshold=0.5).best.total_score == max(c.total_score for c in cs),
      "best is the highest-scoring candidate")

print("\n=== 5. frames ===")
T = np.eye(4); T[:3,3] = [0.4,-0.3,0.5]
T[:3,:3] = np.array([[1,0,0],[0,0,1],[0,-1,0]], float)   # a 90 deg rotation
p_cam = np.array([[0.0,0.0,0.35]])
p_base = camera_to_base(p_cam, T)
check(p_base.shape == (1,3), "camera_to_base returns (N,3)")
back = np.linalg.inv(T) @ np.append(p_base[0],1.0)
check(np.allclose(back[:3], p_cam[0], atol=1e-9), "transform is invertible (no silent scaling)")
K = np.array([[643.,0,642.],[0,642.,365.],[0,0,1.]])
check(np.allclose(deproject(642.,365.,0.4,K), [0,0,0.4], atol=1e-3),
      "principal-point pixel deprojects onto the optical axis")

print("\n=== 6. SceneInput catches the classic input mistakes ===")
rgb = np.zeros((480,640,3), np.uint8)
try:
    SceneInput(rgb, np.full((480,640),500.0,np.float32), K, np.zeros(5)).validate()
    check(False, "millimetre depth should be rejected")
except ValueError as e:
    check("METRES" in str(e), "millimetre depth rejected with a clear message")
try:
    SceneInput(rgb, np.zeros((240,320),np.float32), K, np.zeros(5)).validate()
    check(False, "mismatched depth should be rejected")
except ValueError as e:
    check("ALIGNED" in str(e), "unaligned depth rejected, pointing at the right topic")
SceneInput(rgb, np.full((480,640),0.4,np.float32), K, np.zeros(5)).validate()
ok("a well-formed scene validates")

print("\n=== 7. part prompts are contrastive ===")
pos, neg = ParsedTask("pick up the mug by the handle","mug","handle").part_prompts()
check("handle" in pos and "not the handle" in neg, f"'{pos}' vs '{neg}'")

print("\n" + "="*62)
if fails:
    print(f"{len(fails)} CHECK(S) FAILED:"); [print("  -",f) for f in fails]; sys.exit(1)
print("ALL CHECKS PASSED -- the contract behaves as documented.")
print(f"Hand-eye calibration accuracy on this arm: {CALIBRATION_ACCURACY_M*1000:.1f} mm")
