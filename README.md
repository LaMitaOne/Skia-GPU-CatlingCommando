# Skia GPU Catling Command v0.5

A 3D falling-sand sandbox and real-time strategy game built with Delphi (FMX), Skia4Delphi, and OpenGL 4.3 compute shaders. Command **Catlings**, **Tanks**, and **Helicopters** across a destructible desert voxel battlefield, jump straight into any unit with direct control, or just mess around with sand, water, lava, acid, oil, wood, and explosives.
            
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/LaMitaOne/Skia-GPU-CatlingCommando)    
      

<img height="500" alt="download" src="https://github.com/user-attachments/assets/b7370e72-9136-4e64-80a5-a8062f64877d" />

Sample Video: https://youtu.be/YC0kA5TJYKI   

## Features

### Destructible 3D Falling-Sand Battlefield
* **Live GPU voxel physics**: Sand, salt, gunpowder, and collapsed rubble slide into natural 3D piles; liquids flow and displace each other; fire, lava, and acid react with wood, plants, and oil; explosions carve real craters into the terrain.
* **Seeded arenas, biomes & dam breach**: Random terrain layouts with flat bases, sand-castle walls, dunes, hills, sealed lake basins, river trenches, sand fords, oasis trees, a **Snow** biome (bright surface crust over dark subsoil), and an optional curved destructible retaining dam holding back an elevated reservoir with a dry upper-bank terrace.
* **Scalable world sizes**: 16 presets from `96x48x96` up to `2048x48x2048`—including tall cubic compact worlds (`96x96x96` and `128x128x128`)—with bottom-up `FGridY`-anchored terrain heights and a transparent, material-colored minimap.
* **Level progression & sandbox mode**: Clearing all enemy ground units, helicopters, and structures triggers a `VICTORY` banner and advances to a fresh seeded arena; **Only Build** turns off enemy AI, spawns, and incoming fire so you can experiment freely.

<img height="300" alt="1" src="https://github.com/user-attachments/assets/31119409-ef60-4ee8-b413-42f2464ad4bf" />

### Units & Direct Control
* **Shared RTS roster**: Select, box-select, move, and attack with **Catlings**, **Tanks**, and **Helicopters** from one list, spawn more anytime with **Catling +**, **Tank +**, and **Heli +**, and fight enemy forces that include patrolling and reinforcing helicopters.
* **Catlings**: Compact units with animated legs, wagging tails, and backpack laser emitters (two-stage beam glow and short afterglow).
* **Tanks**: Chamfered side skirts, rear engine louvers, team-colored side shield plates, rotating turrets, terrain slope alignment (`pitch` and `roll`), dual track marks on sand, and a buried state—pile enough bulk material over a tank and it gets stuck until Catlings dig it free.
* **Helicopters**: Fly straight over trenches, water, and sand piles without pathfinding detours, tilting forward in flight and casting angled searchlights at dusk and night.
* **Direct unit takeover**: Press **F** (or click **Control**) to steer the selected Catling, Tank, or Helicopter directly with `WASD` and mouse actions; press **F** or **Esc** to hand it right back to RTS command.
* **Team debris**: Destroyed units scatter loose team-colored armor cubes that fall and settle on the sand.

### Digging, Rocket Silos & Mortars
* **Dig tool**: Short-click to send Catlings to dig a rounded bowl pit (scattering excavated spoil into low mounds further behind them); click and drag to carve a tunnel lined with destructible `mtWall` ceiling and side shoring so passages hold under hills until blasted open.
* **Destructible rocket silos**: Each base has a rocket silo anchor on the ground. While your silo stands, **Mortar** launches sky-clamped parabolic arcs of **Blast**, **Sand**, **Water**, **Oil**, **Lava**, or **Nitro** across the map at your crosshair; lose the silo and mortar fire locks (`SILO LOST`) until reset.

<img height="300" alt="2" src="https://github.com/user-attachments/assets/8283ed16-29cf-4d33-9263-8b4775773f0b" />


### Lighting, Weather & Visual Styles
* **Dynamic time of day**: Adjustable `TimeOfDay` (`Morning`, `Day`, `Evening`, `Night`) drives sun angle, sky gradient, horizon tint, directional vehicle headlights, angled helicopter searchlights, and short-lived radial blast and muzzle flashes on voxels and units.
* **Clouds, weather & Fog of War**: Two-sided, multi-altitude drifting cloud clusters visible from both top-down and upward views, `WeatherMode` (`Auto`, `Clear`, `Rain`, `Snow`), and Fog of War with dark mist banks that hide enemy overlays and minimap dots outside active sight.
* **Selectable render styles**: Switch live between **Voxel** (crisp edges with rock strata on steep cliffs and softer neighborhood normals on natural ground), **Brick** (top-face studs and subtle plastic specular), and **Toon** (three-band cel shading with ink outlines).
* **Ground feedback & tabbed sidebar**: Fading track marks and dust puffs behind moving vehicles, digging Catlings, and mortar impacts, paired with a dockable left/right sidebar split into **Play** and **Settings** tabs whose options persist across resets and new seeds.

## Controls

* **Left click / drag**: Paint the active material, fire the mortar in **Mortar** mode, box- or click-select in **Select** mode, or click (hole) / drag (tunnel) in **Dig** mode.
* **Right click**: Quick move or attack order in RTS mode; cancels **Dig** mode.
* **Right / middle mouse drag**: Orbit camera.
* **Mouse wheel**: Zoom in and out (or scroll the world-size list).
* **WASD / Arrow keys**: Pan camera, or steer the controlled unit.
* **Q / E**: Adjust camera height, helicopter altitude, or catling actions in direct control.
* **F / Esc**: Enter or exit direct control on the selected unit.
* **F1 – F4**: Build/RTS, Mortar, Heli, and Only Build modes.
* **Home**: Reset camera view.

## Running

Open the included project files in Delphi (Win64, FMX with Skia4Delphi) or launch the bundled executable on a system with OpenGL 4.3 support.

## License

MIT


latest Updates:

## v0.5

### World, Terrain & Biomes
- Re-anchored terrain baseline to `FGridY div 3` (bottom-up) with sealed lakebed floors (`Y = 0..2`) and clamped column peaks (`[3, FGridY - 6]`) so `192+` maps keep open sky headroom
- Added tall cubic compact world presets (`96x96x96` and `128x128x128`)
- Added optional dam-breach arena layout with a curved destructible retaining wall (`mtWall` / `mtSoil`), elevated `DamWaterY` reservoir, and dry upper-bank terrace for enemy base and ground spawns
- Added snow biome (`Biome = 3`) with a cool white surface crust over dark subsoil so blasts and digging expose dark craters
- Added softer `3x3x3` neighborhood normals on natural ground and horizontal sedimentary rock strata on steep cliffs (faded by `dAA`)
- Scaled initial camera orbit distance to map size (`~0.72 * Max(FGridX, FGridZ)`)

### Lighting, Sky & Weather
- Added adjustable `TimeOfDay` (`0.0 .. 24.0 h` with `Morning 8.0`, `Day 13.0`, `Evening 18.5`, `Night 23.0` presets) driving sun angle, sky gradient, horizon tint, and smooth dusk/night transition
- Replaced omni-directional unit ground glow with directional forward headlight cones for ground vehicles and angled downward searchlights for helicopters (with exponential roll-off)
- Added short-lived radial blast and muzzle flash point lights (up to 8 concurrent flashes) on voxels and SDF units
- Added two-sided, multi-altitude drifting cloud clusters visible from both top-down RTS angles and upward valley/tunnel views
- Added Fog of War with interpolated visibility, dark rolling mist banks across day and night, and hidden enemy overlays/minimap markers outside active sight
- Added `WeatherMode` (`Auto`, `Clear`, `Rain`, `Snow`) with fine parallaxed rain streaks and small drifting snowflakes

### Units, Gameplay & Digging
- Added enemy helicopters with patrols, combat AI, searchlights, reinforcement production, Fog of War filtering, and Victory tracking
- Added terrain slope alignment (`pitch` and `roll` clamped to `+-0.55 rad`) for ground units plus uphill speed scaling and steep cliff blocking
- Added `VICTORY` banner and automatic next-level progression (`3.0 s` countdown once all enemy air, ground, and structure targets are cleared)
- Clamped ballistic missile arcs inside sky headroom without detonating airborne shots at `FGridY - 1`
- Shaped Catling `Dig` into rounded bowl pits with scattered rear spoil mounds, and lined Catling tunnels (`TryCatlingTunnelStep`) with destructible `mtWall` ceiling and side shoring
- Added hybrid SDF tree canopies with gentle wind sway, plus extra bevels, rear engine louvers, and team-colored side shield plates on SDF tanks

### UI, Settings & Performance
- Added two-tab right-hand panel (`Play` and `Settings`) backed by `TCommandSettings` (`TimeOfDay`, `RenderStyle`, `WeatherMode`, `ShowClouds`, `EnableFogOfWar`, `CameraSpeed`, and mouse/wheel invert flags), preserved across resets and new seeds
- Added `RenderStyle` selector (`Voxel`, `Brick` with top-face studs and plastic specular, and `Toon` cel-shading with ink outlines)
- Lowered minimap opacity so terrain reads clearly underneath
- Added `4x4x4` brick occupancy skipping, dirty-brick wake tracking, compact local AO taps, and `0.75x` dynamic render scaling strictly during active camera movement


----

more Catlings:

- [SkiaDesktopPetBase](https://github.com/LaMitaOne/SkiaDesktopPetBase) — Skia Desktop Pet
- [Skia-MegaCatling](https://github.com/LaMitaOne/Skia-MegaCatling) — 2D MegaCatling (Megaman platformer/shooter)
- [SkiaLemmings](https://github.com/LaMitaOne/SkiaLemmings) — 2D Lemmings/Worms/Portal/Touch hybrid
- [Skia-A-Cats-Life](https://github.com/LaMitaOne/Skia-A-Cats-Life) — 2.5D Isometric cat game
- [Skia-GPU-Catlings](https://github.com/LaMitaOne/Skia-GPU-Catlings) — 2D Lemmings(Catlings)/Worms/Portal/Touch hybrid GPU Version
