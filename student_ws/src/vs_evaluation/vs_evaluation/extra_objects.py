"""Objects added to the lab world after the intermediate presentation (feedback 10.12.2026).

They stand in vs_sim/worlds/vs_world.sdf with their poses in vs_sim/config/targets.yaml, like
the lab targets, and are therefore in view in every run (until 20.12. they were spawned at
runtime for the 'extended' blocks only):
- water_bottle: transparent PET bottle with a white cap. From above the camera mostly sees the
  cap and the table through the body: a hard case for colour- and edge-based detection.
- metal_can: a shiny tin can, the same size as the red can: tests whether "can" is matched by
  shape or by the red colour, and what a specular surface does to the features.
"""

# (target, prompt, symmetry seen from above)
EXTRA_TARGETS = {
    'water_bottle': ('water bottle', 'round'),
    'metal_can': ('metal can', 'round'),
}
# Same levels as run_eval.HARD_PROMPTS: description without noun or colour; trap = colour and
# noun that both occur in the scene, but never together
EXTRA_HARD_PROMPTS = [
    ('water_bottle', 'the transparent object', 'description'),
    ('metal_can', 'the shiny metallic object', 'description'),
    ('water_bottle', 'red bottle', 'trap'),
    ('metal_can', 'metal box', 'trap'),
]
