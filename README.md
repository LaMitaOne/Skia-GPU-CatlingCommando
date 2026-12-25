# Skia GPU Catling Command v0.4

A 3D falling-sand sandbox and real-time strategy game built with Delphi (FMX), Skia4Delphi, and OpenGL 4.3 compute shaders. Command **Catlings**, **Tanks**, and **Helicopters** across a destructible desert voxel battlefield, jump straight into any unit with direct control, or just mess around with sand, water, lava, acid, oil, wood, and explosives.
            
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/LaMitaOne/Skia-GPU-CatlingCommando)    
      
<img height="500" alt="Unbenannt" src="https://github.com/user-attachments/assets/71db0e98-8e6d-48b5-b152-6e8298c472d7" />

Sample Video: https://youtu.be/YC0kA5TJYKI   

## Features

### Destructible 3D Falling-Sand Battlefield
* **Live GPU voxel physics**: Sand, salt, gunpowder, and collapsed rubble slide into natural 3D piles; liquids flow and displace each other; fire, lava, and acid react with wood, plants, and oil; explosions carve real craters into the terrain.
* **Seeded arenas**: Random terrain layouts with flat bases, open sand-castle walls, dunes, hills, lakes, river trenches, sand fords, and oasis trees.
* **Scalable world sizes**: 14 presets from `96x48x96` up to `2048x48x2048`, with height-matched water levels and a transparent, material-colored minimap.
* **Calm sandbox mode**: **Only Build** turns off enemy AI, spawns, and incoming fire so you can experiment freely.

<img  height="300" alt="Unbenannt2" src="https://github.com/user-attachments/assets/f18626b4-b62f-4676-85c0-161a9092446a" />


### Units & Direct Control
* **Shared RTS roster**: Select, box-select, move, and attack with **Catlings**, **Tanks**, and **Helicopters** from one list, and spawn more anytime with **Catling +**, **Tank +**, and **Heli +**.
* **Catlings**: Compact units with animated legs, wagging tails, and backpack laser emitters (two-stage beam glow and short afterglow).
* **Tanks**: Rotating turrets, dual track marks on sand, and a buried state—pile enough bulk material over a tank and it gets stuck until Catlings dig it free.
* **Helicopters**: Fly straight over trenches, water, and sand piles without pathfinding detours.
* **Direct unit takeover**: Press **F** (or click **Control**) to steer the selected Catling, Tank, or Helicopter directly with `WASD` and mouse actions; press **F** or **Esc** to hand it right back to RTS command.
* **Team debris**: Destroyed units scatter loose team-colored armor cubes that fall and settle on the sand.

### Digging, Rocket Silos & Mortars
* **Dig tool**: Short-click to send Catlings to dig a small hide hollow and stay inside in cover; click and drag to carve a `2x2` tunnel from start to finish. Excavated loose material is moved 1:1 and piled up behind them.
* **Destructible rocket silos**: Each base has a rocket silo anchor on the sand. While your silo stands, **Mortar** launches parabolic arcs of **Blast**, **Sand**, **Water**, **Oil**, **Lava**, or **Nitro** at your crosshair; lose the silo and mortar fire locks (`SILO LOST`) until reset.

### Lighting & Battlefield Details
* **Directional desert sun**: Warm sunlight with cool sky/sand fill, short shadows, edge ambient occlusion, specular highlights on water and metal, and distance haze.
* **Ground feedback**: Fading track marks on sand and short-lived dust puffs behind moving vehicles, digging Catlings, and mortar impacts.
* **Dockable sidebar**: Switchable left or right side with grouped mortar/charge buttons, material brushes, unit spawners, and status readout.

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
