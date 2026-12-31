
# ApexRL — Visual Identity Specification

**Status:** Initial visual identity approved; implementation in progress.
**Scope:** Interactive Pygame presentation and visual assets.
**Design direction:** GT3-inspired motorsport, graphite surfaces and Apex cyan.

## 1. Identity

ApexRL's visual identity combines the visual language of a modern
motorsport simulator with the precision and restraint of an engineering
research tool.

The presentation should communicate:

- Performance and precision.
- Motorsport authenticity.
- Technical clarity.
- Consistency across the racing scene and telemetry interface.

The design must remain readable at normal desktop viewing distance.
Decorative effects must not compete with vehicle position, track geometry
or research information.

## 2. Art Direction

The selected direction is a premium, GT3-inspired racing environment.

Core characteristics:

- Dark graphite application surfaces.
- Muted natural terrain.
- Neutral asphalt with visible material separation.
- Red and off-white kerbs.
- Apex cyan as the primary identity colour.
- Amber for selected telemetry and diagnostic information.
- Restrained use of red for critical states and racing details.

Avoid excessive neon, bloom, gradients, decorative labels and effects
that do not communicate simulation state.

## 3. Colour System

All colours are represented as RGB tuples in `ApexPalette`.

### Application surfaces

| Token | HEX | Purpose |
|---|---|---|
| background | #101419 | Obsidian application background |
| surface | #1B2229 | Main panels |
| surface_elevated | #252E36 | Raised panels and controls |
| border | #3A454E | Panel and component boundaries |

### Text

| Token | HEX | Purpose |
|---|---|---|
| text_primary | #EDF1F2 | Primary information |
| text_secondary | #A0ADB6 | Supporting information |
| text_muted | #74828C | Low-priority information |

### Brand and semantic states

| Token | HEX | Purpose |
|---|---|---|
| accent | #22C7C9 | Apex cyan identity and active state |
| accent_hover | #80E1DF | Highlighted cyan state |
| success | #58B98A | Successful or running state |
| warning | #E6A84B | Attention and telemetry |
| danger | #E05252 | Critical state and warnings |

Cyan is an identity accent, not a default colour for every object.
Use neutral colours for most track surfaces.

### Racing environment

| Token | HEX | Purpose |
|---|---|---|
| terrain | #26372F | Grass and natural environment |
| road | #343B42 | Main asphalt |
| road_shoulder | #59645F | Road shoulder transition |
| runoff | #77776D | Paved or gravel runoff |
| road_boundary | #D7DDDE | Track boundaries |
| centerline | #7D898E | Subtle centreline |
| road_marking | #E7E8E2 | Start/finish and road markings |
| kerb_red | #C74442 | Kerb segment |
| kerb_light | #E7E8E2 | Alternating kerb segment |

### Vehicle

| Token | HEX | Purpose |
|---|---|---|
| vehicle | #22C7C9 | Primary livery |
| vehicle_outline | #EDF1F2 | Body separation |
| vehicle_secondary | #252E36 | Secondary body panels |
| vehicle_glass | #141F27 | Canopy and glazing |
| vehicle_tyre | #0D1013 | Tyres |
| vehicle_shadow | #0A0D10 | Contact shadow |

### Diagnostics

| Token | HEX | Purpose |
|---|---|---|
| trajectory | #7BCDB7 | Vehicle history |
| pursuit_target | #E6A84B | Lookahead target |
| pursuit_connection | #E6A84B | Controller target connection |
| sensor_hit | #58B98A | Sensor hit |
| sensor_clear | #E6A84B | No-hit sensor ray |
| sensor_origin | #EDF1F2 | Sensor origin |

## 4. Typography

The initial system uses:

- Segoe UI for interface labels and general text.
- Cascadia Code for numeric and technical values.

The existing `ApexTypography` size hierarchy remains:

| Role | Size |
|---|---:|
| Display | 32 |
| Heading | 20 |
| Subheading | 16 |
| Body | 14 |
| Small | 12 |
| Micro | 10 |

Bundled display and interface fonts may replace system fonts in a later
asset-loading milestone. Font files must include compatible licence
documentation. The application must retain a reliable fallback.

## 5. Spacing and Geometry

The existing `ApexSpacing` tokens remain the shared scale.

| Token | Value |
|---|---:|
| space_1 | 4 |
| space_2 | 8 |
| space_3 | 12 |
| space_4 | 16 |
| space_5 | 24 |
| space_6 | 32 |

Corner radii are 4, 8 and 12 pixels. Default borders and dividers are
one pixel.

World-space geometry and screen-space UI dimensions must remain separate.
Camera zoom must not scale the HUD.

## 6. Rendering Principles

The rendering system must remain a read-only consumer of simulation data.

- Rendering must not advance physics.
- Rendering must not modify track geometry.
- Decorative geometry must not replace authoritative track boundaries.
- Vehicle artwork dimensions are visual dimensions, not collision geometry.
- Effects must be derived from actual simulation state or explicitly
  identified as decorative environment details.
- Static scene layers should be cached where practical.
- Dynamic effects must use bounded storage and predictable update costs.

The track presentation is expected to use separate layers for terrain,
runoff, shoulder, asphalt, kerbs, markings and static environment details.

## 7. Vehicle Direction

The vehicle will use a GT3-inspired top-down silhouette.

Expected visual components:

- Main body shell.
- Four wheels and tyres.
- Front splitter.
- Rear wing.
- Cockpit/canopy.
- Secondary panels and highlights.
- Apex cyan livery.
- Restrained contact shadow.

The sprite must preserve the existing vehicle heading convention and
world-space anchor. Artwork must not change vehicle dynamics or collision
geometry.

## 8. HUD Direction

Two presentation modes are planned:

### Race mode

Prioritize speed, lap, progress, elapsed time, driving mode and lifecycle
status. Keep the scene unobstructed.

### Research mode

Expose selected diagnostics such as sensor rays, trajectory, controller
target, physics step and render performance.

Diagnostic overlays must be independently controllable and visually
subordinate to the vehicle and road.

## 9. Performance and Resolution

The initial implementation retains Pygame-ce.

- Render at the actual display resolution.
- Avoid full-scene supersampling by default.
- Cache static track layers.
- Avoid repeated transformations of already transformed assets.
- Bound particle and trajectory storage.
- Avoid per-frame full-screen pixel processing.
- Profile rendering separately from physics.

The target is a stable 60 FPS presentation on the development laptop.
This is a target to measure, not a guaranteed result.

## 10. Acceptance Criteria

The visual identity pass is complete when:

1. Track materials are visually distinguishable.
2. Kerbs and road markings align with track geometry.
3. The vehicle is recognizable as a GT3-inspired racing car.
4. The palette is consistent across scene and HUD.
5. Cyan is used selectively and consistently.
6. Overview and follow cameras remain readable.
7. Diagnostic overlays do not dominate race presentation.
8. The HUD remains legible at supported window sizes.
9. Rendering does not alter simulation state or determinism.
10. Performance is measured and documented.

## 11. Implementation Status

This document records the approved direction and initial semantic tokens.
It does not claim that the track materials, vehicle artwork, effects or
new HUD layouts have already been implemented.
