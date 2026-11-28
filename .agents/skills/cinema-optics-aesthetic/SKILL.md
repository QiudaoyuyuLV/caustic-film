---
name: cinema-optics-aesthetic
description: >-
  Architectural natural light cinema aesthetic bible, physical optics and Blender
  Cycles OptiX/AgX playbook, and mandatory director QA checklist. Use whenever
  working on CAUSTIC (caustic-film), procedural optical or caustic rendering,
  Blender Cycles look-dev/lighting/materials, or visual QA to preserve visual
  taste and prevent regressions across context compactions.
---

# Cinema Optics Aesthetic & Blender Cycles Playbook

Use this skill to anchor aesthetic direction, physical accuracy, and visual QA before editing any optics tracer, Blender scene/shader script, or look-dev/animation pipeline—especially after context compactions or when starting a new session.

## Canonical Reference Manuals

Read the detailed manuals in `./references/` whenever you need exact verified numbers or shader recipes:

- [Aesthetic Bible v7](./references/AESTHETIC_BIBLE_v7.md) — Architectural Natural Light Cinema direction, palette, L01–L10 validated benchmarks, and explicit anti-patterns.
- [Optics & Blender Playbook](./references/OPTICS_AND_BLENDER_PLAYBOOK.md) — Exact physics/geometry/Cycles OptiX fixes (Nishita sky scaling, nephroid cusp geometry, triplanar underwater projection, aquamarine volume absorption, sculpted `dalle-de-verre`, obtuse `98°` ball-lens droplets, partial-coherence Airy fringes, Blender 4.5.9 engineering rules).
- [Director QA Checklist](./references/DIRECTOR_QA_CHECKLIST.md) — Two-phase look-dev gate, quantitative pixel thresholds, diagnostic isolation order, and anti-drift verification steps.

## Non-Negotiable Rules Summary

1. **Look-Dev Gate First**: Never run multi-hundred-frame batch renders until every hero still (`1440×1080`, 16-bit PNG) passes both numeric QA (`clip_gt_98 <= 0.005`, lit `dark_lt_03 <= 0.05`, no washed-out highlights) and visual inspection on a unified contact sheet.
2. **Diagnose Physics Before Shaders**: If a caustic looks missing or smeared, check photon map percentiles (`mean`, `p99`, `max`) and 2D spatial bounds first before tweaking Cycles emission gain.
3. **Never Regress Into Past Failures**:
   - No infinite Backrooms pool tunnels (always bounded courtyard + steps + open Nishita sky at calibrated `Strength ~0.055`).
   - No smeared vertical/horizontal underwater caustics (always triplanar normal branching via `Geometry.Normal`).
   - No flat MS-Paint stained glass (always subdivided 3D wavy `dalle-de-verre` + Voronoi spatial density + high-contrast exterior backdrop).
   - No obtuse-angle droplet truncation (`R_emit = Rs * 1.15`, `a0 = math.radians(theta_deg)`, hydrophobic `~98°` bead).
   - Keep external Numba/SciPy/PIL python strictly separate from Blender's bundled Python (`bpy/bmesh/mathutils/numpy`), and serialize OptiX GPU processes one at a time.
