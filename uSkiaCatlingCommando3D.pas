{*******************************************************************************
  TSkiaCatlingCommando3D (Skia4Delphi + OpenGL 4.3 Compute Shader Hybrid)
********************************************************************************

  Real-time 3D voxel falling-sand RTS ("Catling Command") rendered inside an
  FMX Skia4Delphi control (TSkiaCustomThreadedBase derivative), visually
  inspired by the glowing, soft-particle look of Yutani C.H.A.O.S.

  The whole simulation lives on the GPU. A dedicated offscreen OpenGL 4.3
  Core context is created inside the background render thread and drives
  the compute passes of the fixed 25 Hz tick:

    1. COMMANDS  - applies brush strokes, clear commands and seeded arena
                   generation (bases, silos, hills, lakes/fords, trees).
    2. UNITS     - applies one-shot voxel stamps (team debris cubes, wreck
                   debris, mortar payload balls, debris clears) and marks
                   their 8x8x8 occupancy cells.
    3. DETONATE  - 3D sphere explosions (Nitro / gunpowder / shells) with
                   integrity damage, ignition and knockback velocity.
    4. PLAN      - per-voxel movement intents + atomic destination claims
                   (powders, collapsed rubble and loose team armor slide
                   into all 8 diagonal directions -> real 3D cones; liquids
                   displace by density; gases rise).
    5. PHYSICS   - resolves the claims into the ping-pong voxel SSBO and runs
                   the receiver-side reaction table for all materials,
                   including bottom-supported statics for Wall and Wood.
    6. RENDER    - per-pixel 3D DDA voxel raymarcher with soft round particle
                   splats, translucency with depth absorption, desert sun,
                   short shadows, edge AO, procedural 3D SDF units/silos,
                   two-stage laser beams, track marks and flat dust veils.

  The finished frame is wrapped zero-overhead via TSkImage.MakeFromRaster
  (GL_BGRA -> BGRA8888, async ping-pong PBO readback) and composited onto the
  Skia canvas together with a clickable, dockable sidebar (left or right),
  transparent material-coloured minimap and status overlay.

  World: fourteen presets from 96x48x96 up to 2048x48x2048 (every axis a
  multiple of 8) in a ping-pong SSBO (one uint32 per voxel: material | life
  | velocity | tap-spawn | integrity), dispatched in 3D workgroups of
  local_size 4x4x4. Buffers are reallocated per active preset (Int64 /
  NativeInt sizes with glGetError OOM fallback), uGridDim passes the active
  bounds, and the ground line stays low (Y = 18..22 at Y = 48 / Y = 24..28
  at Y = 64).

  RTS features: full unit list (sukTank, sukSoldier / Catling, sukHeli)
  with unified direct control via FControlledUnitIdx (F / Control button,
  F / Esc returns to RTS), destructible rocket silos, dynamic arena water
  level (BaseH - 2), open sand-castle base walls, seeded terrain variants
  (dunes, river, trench + fords, lake, oasis trees), the dig tool (hide
  hole / tunnel) and the FX SSBO (binding 11) for track marks (96) and
  dust (32).

  Controls:
    - Left mouse  : paint selected material (cursor sphere shown), fire
                    mortar in Mortar mode, fire rocket in Heli mode, box /
                    click select when Select is armed, click (hole) or drag
                    (tunnel) in Dig mode.
    - Right / middle mouse drag : orbit 3D camera (yaw / pitch).
    - Right click : quick move / attack order in Build/RTS; cancels Dig mode.
    - Mouse wheel : zoom (0.12..14.0) or scroll the open world size list.
    - WASD / Arrows : pan camera (or steer controlled unit / Heli mode).
    - Q / E       : camera height (or heli altitude / catling special & dig).
    - F / Esc     : toggle direct control on selected unit / exit or deselect.
    - F1..F4      : Build/RTS, Mortar, Heli, Only Build. Home resets view.

  Author:  Lara Miriam Tamy Reschke
  License: MIT

*******************************************************************************}

unit uSkiaCatlingCommando3D;
{$Q-}
{$R-}


interface

uses
  System.SysUtils, System.Types, System.Classes, System.Math, System.UITypes,
  System.SyncObjs, Winapi.Windows, FMX.Types, FMX.Controls, FMX.Skia,
  System.Skia, uSkiaCustomThreadedBase, uSkiaCatlingCommando3DShaders, uSkiaCatlingCommandoGame;

const
  { World size presets - every axis a multiple of 8. The ACTIVE size is a
    runtime uniform (uGridDim in the shaders) instead of fixed constants;
    the voxel / plan / claim SSBOs are allocated for the ACTIVE preset and
    cleanly reallocated (Int64/NativeInt sizes) whenever the preset changes,
    so a 2048-wide world only ever occupies memory while it is actually
    selected. All dispatches stay true 3D workgroup dispatches (dim div 4,
    no 1D limit is ever hit: 2048/4 = 512 groups per axis, and 512^3 total
    groups is far above the 65535 limit ONLY in the Y dimension - X/Z are
    separate limits of 2^31-1, so even 2048-wide worlds dispatch fine).
    The flat (Y = 48) and normal (Y = 64) families keep the ground line low
    (Y = 18..22 / Y = 24..28) so no unnecessarily thick sand block forms. }
  WORLD_PRESETS: array[0..13, 0..2] of Integer = (
    (96, 48, 96),        // 0: compact / integrated GPU
    (128, 48, 128),     // 1: standard flat
    (128, 64, 128),     // 2: standard
    (192, 48, 192),     // 3: medium flat
    (256, 64, 256),     // 4: large
    (384, 48, 384),     // 5: very large flat
    (512, 64, 512),     // 6: huge / RTX
    (768, 48, 768),     // 7: ultra flat / RTX
    (768, 64, 768),     // 8: ultra / RTX
    (1024, 48, 1024),   // 9: max flat / RTX
    (1024, 64, 1024),   // 10: max / RTX
    (1280, 48, 1280),   // 11: test 78.6M / RTX
    (1536, 48, 1536),   // 12: test 113.2M / RTX
    (2048, 48, 2048));  // 13: test 201.3M / RTX
  WORLD_PRESET_COUNT = 14;
  DEFAULT_GRID_PRESET = 0;

  { Flat ground line of the arena: Y = 18..22 at GridY = 48, Y = 24..28 at
    GridY = 64 - a thin sand floor leaves the upper half of the box for
    combat while trenches can still be carved into the floor. }
  ARENA_BASE_LOW = 18;
  ARENA_BASE_HIGH = 22;
  ARENA_BASE_LOW64 = 24;
  ARENA_BASE_HIGH64 = 28;

  { Fixed physics tick: the cell simulation runs decoupled from the render
    rate (25 Hz), camera and rendering stay free. }
  TICK_HZ = 25;
  TICK_INTERVAL = 1.0 / TICK_HZ;
  MAX_TICKS_PER_FRAME = 4;

  { Command buffer (8 uints per command, see SRC_COMMANDS). Sized for the
    seeded scatter: 3..5 hills of up to 9 layers plus up to 34 smaller trees
    next to the arena base commands (the pass evaluates every command for
    every voxel once per rebuild, so the budget stays deliberately tight
    for fast 1024+ map builds). }
  MAX_COMMANDS = 224;
  CMD_FIELD_COUNT = 8;
  CMD_SPHERE = 1;
  CMD_CLEAR = 2;
  CMD_BOX = 3;
  CMD_SHELL = 4;

  { Blast queue: [0] = count, then voxelIdx, radius*4, force triples }
  BLAST_QUEUE_MAX = 16;
  BLAST_QUEUE_UINTS = 64;

  { CPU blast queue of the game layer (mortar / rockets / shells) }
  MAX_CPU_BLASTS = 48;
  { Unit voxel stamps (clear + write records of 4 uints) }
  MAX_UNIT_STAMPS = 8192;
  { SDF unit render buffer - one record of 12 floats per unit: pos xyz,
    heading, kind + flags, cat state / heli pitch, turret yaw, shudder,
    laser vis timer, laser target xyz. The two ROCKET SILOS ride along as
    extra records (kindflags bit 5) while they stand - uploaded every
    render frame after the CPU prefilter. }
  MAX_SDF_UNITS = 96;
  SDF_UNIT_FLOATS = 12;

  { FX render buffer (binding 11) - the track marks (96 records of 7
    floats: X, Z, DirX, DirZ, Width, Age, MaxAge) and the flat dust puffs
    (32 records of 7 floats: X, Y, Z, Radius, Age, MaxAge, pad) of the game
    layer ring buffers, each prefixed by their live count. Pure render
    data for SRC_RENDER (soft MAT_SAND darkening + warm sand veils). }
  FX_TRACK_MAX = 96;
  FX_DUST_MAX = 32;
  FX_REC_FLOATS = 7;
  FX_DUST_BASE = 2 + FX_TRACK_MAX * FX_REC_FLOATS;       // = 674
  FX_FLOATS = FX_DUST_BASE + FX_DUST_MAX * FX_REC_FLOATS; // = 898

  { Pick result: 8 floats (mode, voxelIdx, hit xyz, normal xyz) }
  PICK_DATA_FLOATS = 8;
  PICK_DATA_BYTES = PICK_DATA_FLOATS * 4;

  { World-space box of the simulation (mirror of the shader constants) }
  BOX_MIN_X = -0.60;
  BOX_MIN_Y = -0.50;
  BOX_MIN_Z = -0.60;
  BOX_MAX_X = 0.60;
  BOX_MAX_Y = 0.50;
  BOX_MAX_Z = 0.60;
  VOXEL_WORLD = 0.0125;

  { Camera }
  CAMERA_FOV_Y = 52 * PI / 180.0;

  { Toolbar button ids }
  BTN_BRUSH_MINUS = 100;
  BTN_BRUSH_PLUS = 101;
  BTN_RESET = 102;
  BTN_DOCK_SWITCH = 107;
  BTN_MODE_FIRST = 109;    // 109..112 -> Build/RTS, Mortar, Heli, Only Build
  BTN_SPAWN_TANK = 113;
  BTN_SPAWN_SOLDIER = 114;
  BTN_SELECT_SHOOT = 115;  // combined RTS Select / Shoot command tool
  { BTN_SPAWN_HELI sits on its OWN id 133, safely outside the world-size
    range 116..129 - see the uniqueness table below. }
  BTN_SPAWN_HELI = 133;    // "Heli +" - a new heli over the base
  BTN_CONTROL_UNIT = 131;  // take over the selected unit (like hotkey F)
  { Compact "Dig" button directly NEXT to Select - issues the dig order
    (CatState = 1 + the 1:1 sand heap behind the digger) to the selected
    catlings, or sets the dig target on the next field click. }
  BTN_DIG = 134;           // "Dig" - shovel order for catlings
  { The Mortar mode button sits DIRECTLY ABOVE the charge row as a small
    group with a shared frame - the charge ids neighbour it tightly. }
  BTN_MORTAR_GROUP = 132; // mortar button of the charge group
  BTN_WORLD_FIRST = 116;   // 116..129 -> the fourteen world size presets
  BTN_WORLD_LAST = 129;
  BTN_WORLD_COMBO = 130;   // closed combo row (opens the dropdown list)
  BTN_CHARGE_FIRST = 140;   // 140..145 -> mortar charges (Blast..Nitro)
  BTN_CHARGE_COUNT = 6;

  { BUTTON ID UNIQUENESS TABLE (verified - no duplicate ids anywhere):
      0..16        17 material buttons (ID = index into MATERIAL_BUTTONS)
      100 BTN_BRUSH_MINUS, 101 BTN_BRUSH_PLUS, 102 BTN_RESET
      107 BTN_DOCK_SWITCH
      109..112     4 mode buttons (BTN_MODE_FIRST..+3)
      113 BTN_SPAWN_TANK, 114 BTN_SPAWN_SOLDIER
      115 BTN_SELECT_SHOOT, 131 BTN_CONTROL_UNIT, 132 BTN_MORTAR_GROUP
      116..129     14 world presets (BTN_WORLD_FIRST..BTN_WORLD_LAST)
      130 BTN_WORLD_COMBO
      133 BTN_SPAWN_HELI, 134 BTN_DIG
      140..145     6 mortar charges (BTN_CHARGE_FIRST..+5)
      1000+i       rows of the open world combo dropdown
    ComputeToolbar, HitTestToolbar, ToolbarClicked and DrawHUD all share
    exactly these values. }

type
  { Game modes of the sidebar / F1..F4. sbmOnlyBuild disables the enemy AI,
    the enemy spawns and all enemy fire - a calm sandbox for building and
    physics testing (the player keeps every building tool). sbmDig is the
    DIG TOOL target mode - armed by the Dig button, it stays active (and
    the button stays highlighted) until a hide-hole / tunnel order was set
    or Esc / a right click cancels it. It has no mode button in the 2x2
    grid (F1..F4 keep their slots) and its ordinal sits BEHIND the four
    UI modes on purpose. }
  TSandboxMode = (sbmBuild, sbmMortar, sbmHeli, sbmOnlyBuild, sbmDig);

  { NOTE: TSbxUnitKind (sukTank / sukSoldier) is declared in uSkiaCatlingCommandoGame and used from there. }

  { 3D scene presets (also reachable from code via LoadPreset) - the Arena is the single battle field preset. }
  TPowder3DPreset = (pdArena);

  { Simple 3D vector used for the orbit camera }
  TVec3 = record
    X, Y, Z: Single;
  end;

  {$SCOPEDENUMS ON}
  TMaterialType = (
    mtEmpty, mtSand, mtWater, mtWall, mtWood, mtFire,
    mtPowder, mtNitro, mtTap, mtEraser, mtOil,
    mtLava, mtSteam, mtAcid, mtSalt, mtPlant, mtIce,
    { sandbox battle: unit armor clusters (player cyan / enemy red) }
    mtArmorP, mtArmorE
  );
  {$SCOPEDENUMS OFF}


  { Toolbar button kinds for layout + hit-testing (used on both threads).
    bkDig = the compact shovel button next to Select. }
    TPowderButtonKind = (bkMaterial, bkDock, bkBrushMinus, bkBrushPlus, bkReset,
    bkWorld, bkMode, bkSpawn, bkSelect, bkDig, bkCharge, bkMortarGroup, bkControl);

  TPowderButton = record
    Kind: TPowderButtonKind;
    ID: Integer;
    Rect: TRectF;
  end;

  TPowderToolbar = record
    { 1 dock + 17 materials + 2 brush + 1 reset + 1 select + 1 dig + 1 world
      combo + 4 modes + 1 mortar group + 6 charges + 3 spawns + 1 control
      = 40 buttons. The array keeps generous slack so future rows never
      overflow. }
    Buttons: array[0..55] of TPowderButton;
    Count: Integer;
    BarRect: TRectF;
    { Common frame rect of the mortar + charge group }
    GroupRect: TRectF;
    ShowLabels: Boolean;
  end;

  { Material toolbar entry (18 materials, same order as the buttons) }
  TMaterialButtonDef = record
    Mat: TMaterialType;
    Caption: string;
    Swatch: TAlphaColor;
  end;

  TSkiaCatlingCommando3D = class(TSkiaCustomThreadedBase)
  private
    { Offscreen OpenGL 4.3 context - created ONLY on the render/worker thread }
    FDummyWnd: HWND;
    FDummyDC: HDC;
    FGLContext: HGLRC;
    FGLInitialized: Boolean;
    FGLFailed: Boolean;
    FErrorMsg: string;

    { True while the mouse is over the sidebar or info panel (worker thread) }
    FOverUI: Boolean;

    { Compute programs }
    FCmdProgram: Cardinal;
    FDetonateProgram: Cardinal;
    FPlanProgram: Cardinal;
    FPhysProgram: Cardinal;
    FRenderProgram: Cardinal;

    { GPU buffers }
    FVoxels: array[0..1] of Cardinal;      // ping-pong voxel SSBOs
    FPlanBuf: Cardinal;                     // movement intents
    FClaimBuf: Cardinal;                    // atomic destination claims
    FCmdBuf: Cardinal;                      // CPU command list upload
    FBlastQueue: array[0..1] of Cardinal;   // ping-pong explosion queues
    FPickBuf: Cardinal;                      // GPU mouse pick result
    FPickPBOs: array[0..1] of Cardinal;     // pick readback ping-pong
    FGridIndex: Integer;                    // 0/1: which voxel buffer is current
    FBlastIndex: Integer;                   // 0/1: which blast queue is read
    FFrame: Cardinal;

    { Output texture + async image readback }
    FOutputTex: Cardinal;
    FTexWidth: Integer;
    FTexHeight: Integer;
    FPixelBuffer: TBytes;
    FPBOs: array[0..1] of Cardinal;
    FPBOSize: NativeInt;
    FPBOIndex: Integer;
    FPBOHasData: Boolean;

    { Uniform locations }
    FLocCmd_Frame: Integer;
    FLocCmd_Count: Integer;
    FLocDet_Frame: Integer;
    FLocPlan_Frame: Integer;
    FLocPhys_Frame: Integer;
    FLocR_Res: Integer;
    FLocR_CamPos: Integer;
    FLocR_CamFwd: Integer;
    FLocR_CamRight: Integer;
    FLocR_CamUp: Integer;
    FLocR_TanFov: Integer;
    FLocR_Time: Integer;
    FLocR_GroundY: Integer;
    FLocR_MousePix: Integer;
    FLocR_PickActive: Integer;
    FLocR_CursorPos: Integer;
    FLocR_CursorRadius: Integer;
    FLocR_CursorVisible: Integer;

    { Shared UI state (guarded by FParamLock) }
    FParamLock: TCriticalSection;
    FMousePos: TPointF;
    FPainting: Boolean;
    FOrbiting: Boolean;
    FOrbitLast: TPointF;
    FSelectedMaterial: TMaterialType;
    FBrushRadius: Integer;
    FPendingPreset: Integer;
    FPendingClear: Boolean;
    FGroundLevel: Integer;
    FSidebarRight: Boolean;          // toolbar on the right side of the viewport

    { Orbit camera state (guarded by FParamLock) }
    FYaw: Single;
    FPitch: Single;
    FDist: Single;
    FTargetX, FTargetY, FTargetZ: Single; // camera look-at target (pannable)

    { Mouse pick result (worker thread only) }
    FPickData: array[0..PICK_DATA_FLOATS - 1] of Single;
    FPickHasData: Boolean;
    FPickIndex: Integer;
    FPickMode: Integer;               // 0 = miss, 1 = voxel hit, 2 = ground
    FPickX, FPickY, FPickZ: Integer;  // hit voxel
    FPickNX, FPickNY, FPickNZ: Single; // hit surface normal
    FPickGX, FPickGZ: Integer;        // ground plane hit column

    { Viewport size of the last frame (worker thread only) }
    FViewW: Integer;
    FViewH: Integer;

    { Command list (worker thread only) }
    FCmdData: array[0..MAX_COMMANDS * CMD_FIELD_COUNT - 1] of Cardinal;
    FCmdCount: Integer;

    { Compute-thread FPS measurement }
    FGPUFrameCount: Integer;
    FGPULastTime: Double;
    FGPURealFPS: Integer;

    { ---- Sandbox battle (uSkiaCatlingCommandoGame) -------------------------- }
    { Runtime grid dimensions (multiples of 8; the SSBOs are sized for the
      ACTIVE preset and reallocated on every switch, uGridDim tells the
      shaders the active region) }
    FGridX, FGridY, FGridZ: Integer;
    FWorkX, FWorkY, FWorkZ: Integer;      // dispatch = dim div 4
    FGridPreset: Integer;                 // index into WORLD_PRESETS
    FBoxMinX, FBoxMinY, FBoxMinZ: Single; // world-space box of the simulation
    FBoxMaxX, FBoxMaxY, FBoxMaxZ: Single;

    { Fixed-tick accumulator (25 Hz simulation, free render rate) }
    FLastFrameTime: Double;
    FTickAccum: Double;

    { Game layer (state owned by the worker thread) }
    FGame: TSandboxGame;
    FMode: TSandboxMode;
    FSharedSelCount: Integer;             // selection count for the UI thread

    { Pending UI intents (guarded by FParamLock) }
    FPendingGameMode: Integer;            // -1 = none
    FPendingWorldSize: Integer;           // -1 = none
    FPendingSpawnUnit: Integer;           // 0 none, 1 tank, 2 catling
    FPendingMoveOrder: Boolean;
    FPendingMoveX, FPendingMoveZ: Integer; // -1 = use the 3D pick
    FPendingMortar: Boolean;
    FPendingRocket: Boolean;
    FPendingDeselect: Boolean;
    FPendingSelectClick: Boolean;        // short LMB click of the Select tool
    { DIG TOOL pending intents (guarded by FParamLock). FPendingDigRelease is
      set on MouseUp of the dig mode; the worker then resolves FDigStart*
      (the pick captured at the press) + its own current pick into a hide
      hole (3D dist < 3.0) or a tunnel order. }
    FPendingDigRelease: Boolean;
    { Dig start point captured on MouseDown of the dig mode
      (a copy of the published shared pick of that frame). }
    FDigStartMode: Integer;               // 0 = miss, 1 = voxel hit, 2 = ground
    FDigStartPX, FDigStartPY, FDigStartPZ: Integer;
    FDigStartGX, FDigStartGZ: Integer;
    FDigDragUI: Boolean;                  // LMB currently held in the dig mode
    { The pick of the last rendered frame, published by the worker for the
      MAIN thread (the dig tool captures its start point on MouseDown,
      which runs on the main thread). }
    FSharedPickMode: Integer;
    FSharedPickX, FSharedPickY, FSharedPickZ: Integer;
    FSharedPickGX, FSharedPickGZ: Integer;
    FPendingMortarCharge: Integer;        // -1 = none, else 0..5 charge index
    FKeys: array[0..255] of Boolean;      // held key state (KeyDown/KeyUp)
    FSelectDrag: Boolean;                 // box select running (Shift or tool)
    FSelectMoved: Single;                 // drag distance of the current select
    FSelectTool: Boolean;                  // Select/Shoot tool armed (no painting)
    FMortarCharge: Integer;              // 0..5 selected mortar charge
    FSelectX0, FSelectY0, FSelectX1, FSelectY1: Single; // screen rect
    FOrbitMoved: Single;                  // right-drag distance (click vs orbit)
    { Unified direct control. True = the selected unit was taken over; the
      worker translates it into FGame.ControlSelectedUnit / ReleaseControl
      and feeds TSbxControlInput from the held keys. }
    FPendingControlToggle: Boolean;
    FControlledActive: Boolean;           // worker-side mirror for the HUD
    { one-shot LMB / RMB intents of the directly controlled unit }
    FPendingControlFire: Boolean;
    FPendingControlDig: Boolean;

    { Heightmap / occupancy readback }
    FHeightTex: Cardinal;                 // R8UI W x Z topmost solid voxel
    FSurfaceTex: Cardinal;                // R8UI W x Z surface material id
    FOccTex: Cardinal;                    // R8UI 3D occupancy (W/8 x H/8 x Z/8)
    FHeightPBOs: array[0..1] of Cardinal; // ping-pong GL_PIXEL_PACK_BUFFERs
    FSurfPBOs: array[0..1] of Cardinal;   // surface material readback PBOs
    FHeightPBOIndex: Integer;
    FSurfPBOIndex: Integer;
    FHeightHasData: Boolean;
    FSurfHasData: Boolean;
    FHeightValid: Boolean;
    FHeightMap: TBytes;                   // W*Z bytes, topmost solid voxel
    FSurfaceMap: TBytes;                  // W*Z bytes, surface material ids
    FMinimapImage: ISkImage;              // cached heightmap image
    FMinimapBits: TBytes;                 // backing raster of FMinimapImage
    FMinimapDirty: Boolean;

    { World size combo box: closed row shows the active size, clicking it
      opens a scrollable dropdown list over the play field. The dropdown
      state is worker-thread render state, the pending index travels
      through FPendingWorldSize as usual. }
    FWorldComboOpen: Boolean;
    FWorldComboScroll: Integer;          // first visible row of the dropdown

    { Arena random layout seed: every Reset / world rebuild picks one of the
      tank-suitable terrain variants through this seed; -1 = random. }
    FArenaSeed: Integer;

    { uMaxActiveY of the ray clip box + tMax ray length }
    FLocR_MaxActiveY: Integer;
    FLocR_TMax: Integer;
    FLocR_UnitCount: Integer;
    FMaxActiveY: Integer;                 // cached clip height (voxels)
    FTMax: Single;                         // raymarch distance limit
    { SDF unit render SSBO (binding 10) + CPU staging }
    FSdfUnitBuf: Cardinal;
    FSdfUnitData: array[0..MAX_SDF_UNITS * SDF_UNIT_FLOATS - 1] of Single;
    FSdfUnitCount: Integer;
    { FX render SSBO (binding 11) + CPU staging - track marks + dust puffs
      of the game layer ring buffers. }
    FFxBuf: Cardinal;
    FFxData: array[0..FX_FLOATS - 1] of Single;
    { Chase camera of the directly controlled unit }
    FChaseYaw: Single;                     // last chase heading (smoothed)

    { New compute programs + uniforms }
    FHeightProgram: Cardinal;
    FOccProgram: Cardinal;
    FUnitsProgram: Cardinal;
    FLocCmd_Grid: Integer;
    FLocDet_Grid: Integer;
    FLocPlan_Grid: Integer;
    FLocPhys_Grid: Integer;
    FLocR_Grid: Integer;
    FLocHeight_Grid: Integer;
    FLocOcc_Grid: Integer;
    FLocUnits_Grid: Integer;
    FLocUnits_Start: Integer;
    FLocUnits_Count: Integer;
    FLocUnits_Phase: Integer;
    FCpuBlastBuf: Cardinal;               // SSBO binding 8
    FUnitStampBuf: Cardinal;              // SSBO binding 9
    FCpuBlastData: array[0..MAX_CPU_BLASTS * 3] of Cardinal;
    FStampData: array[0..1 + MAX_UNIT_STAMPS * 4] of Cardinal;

    { Last render camera (worker) for the HUD projection }
    FCamEye, FCamFwd, FCamRight, FCamUp: TVec3;
    FCamTanX, FCamTanY: Single;

    { GL plumbing }
    function InitOffscreenGL: Boolean;
    procedure CleanupOffscreenGL;
    procedure EnsureOutputTexture(W, H: Integer);
    { Allocates a zero-filled SSBO. Returns False when the driver rejected the
      allocation (GL_OUT_OF_MEMORY / GL_INVALID_VALUE) - OOM fallback. }
    function CreateZeroSSBO(var Buf: Cardinal; SizeBytes: NativeInt; ClearValue: Cardinal): Boolean;
    procedure RunSimulationTick(const ATime: Double);
    procedure RenderFrame(const ATime: Double; ViewW, ViewH, SimW, SimH: Integer);

    { Command list + presets }
    procedure AddCmd(const Fields: array of Cardinal);
    procedure AddClearCmd;
    procedure AddSphereCmd(AX, AY, AZ, ARadius: Integer; AMat: TMaterialType; AScatter: Boolean);
    procedure AddBoxCmd(AX0, AX1, AY0, AY1, AZ0, AZ1: Integer; AMat: TMaterialType);
    procedure AddShellCmd(ACX, ACZ, AY0, AY1: Integer; AOuter, AInner: Single; AMat: TMaterialType);
    procedure BuildPresetCommands(APreset: Integer);
    procedure BuildCommands;

    { Pick + camera }
    procedure UpdatePickFromData;
    function ComputePaintCenter(AMat: TMaterialType; ALevel: Integer; out CX, CY, CZ: Integer): Boolean;
    procedure ComputeCamera(out Eye, Fwd, Right, Up: TVec3);
    procedure ComputeHeliCamera(out Eye, Fwd, Right, Up: TVec3);
    { Chase camera of the directly controlled unit - follows Pos + Heading of
      the unit, clipped to PlayRect so the sidebar stays free; returns
      False while the RTS camera should stay active. }
    function ComputeChaseCamera(out Eye, Fwd, Right, Up: TVec3): Boolean;
    { Builds the unified TSbxControlInput from the held keys + the mouse
      (turret aim / dig / fire / special), consumed per tick. }
    function ControlInputFromKeys: TSbxControlInput;
    { Recompute FMaxActiveY (ray clip) + FTMax per frame. }
    procedure UpdateMaxActiveY;
    { Fills the SDF unit buffer with all units that survive the CPU prefilter
      (behind camera / beyond tMax + 8 dropped), then uploads it into the
      render SSBO (binding 10). }
    procedure UploadSdfUnits(const Eye, Fwd: TVec3);
    { Uploads the track marks + dust puffs of the game layer ring buffers
      into the FX SSBO (binding 11) for SRC_RENDER. }
    procedure UploadFxBuffers;
    function VoxelToWorld(X, Y, Z: Integer): TVec3;
    function WorldToView(const P: TVec3): TPointF;

    { Sandbox battle helpers (worker thread unless noted otherwise) }
    procedure ApplyPendingGameActions;
    procedure ApplyWorldSize(APreset: Integer);
    procedure BuildGameCommands;
    procedure UploadGameBuffers;
    function UploadStamps(ArmorOnly: Boolean; out ClearCnt, WriteCnt: Integer): Boolean;
    procedure RunUnitsPass(ClearCnt, WriteCnt: Integer);
    function HeliInputFromKeys: TSbxHeliInput;

    { HUD (drawn in RenderEffect on the worker thread) }
    { Swatch colour of the currently selected mortar charge - the mortar
      button derives its warm, slightly brightened colour from it so both
      visibly belong together. }
    function ChargeBaseColor: TAlphaColor;
    function ComputeToolbar(W, H: Single): TPowderToolbar;
    function HitTestToolbar(X, Y, W, H: Single): Integer;
    function HitTestWorldCombo(X, Y, W, H: Single; Fallback: Integer): Integer;
    procedure ToolbarClicked(ID: Integer);
    procedure DrawHUD(const ACanvas: ISkCanvas; ViewW, ViewH: Integer);
    function MinimapRect(W, H: Single): TRectF;
    function PlayRect(W, H: Single): TRectF;
    procedure RebuildMinimapImage;
    procedure DrawMinimap(const ACanvas: ISkCanvas; ViewW, ViewH: Integer);
    procedure DrawWorldCombo(const ACanvas: ISkCanvas; ViewW, ViewH: Integer);
    procedure DrawCockpit(const ACanvas: ISkCanvas; const APlay: TRectF);
    { Compact control hints + HP of the directly controlled unit, drawn
      instead of the fixed cockpit while the chase camera runs. }
    procedure DrawChaseHints(const ACanvas: ISkCanvas; const APlay: TRectF);
    procedure DrawGameOverlay(const ACanvas: ISkCanvas; ViewW, ViewH: Integer);

    { Setters }
    procedure SetSelectedMaterial(Value: TMaterialType);
    procedure SetBrushRadius(Value: Integer);
    procedure SetGroundLevel(Value: Integer);
    procedure SetSidebarRight(Value: Boolean);
    function GetRealFPS: Integer;
  protected
    procedure RenderEffect(const ACanvas: ISkCanvas; const ADest: TRectF; const ATime: Double); override;
    procedure MouseDown(Button: TMouseButton; Shift: TShiftState; X, Y: Single); override;
    procedure MouseMove(Shift: TShiftState; X, Y: Single); override;
    procedure MouseUp(Button: TMouseButton; Shift: TShiftState; X, Y: Single); override;
    procedure MouseWheel(Shift: TShiftState; WheelDelta: Integer; var Handled: Boolean); override;
    procedure KeyDown(var Key: Word; var KeyChar: Char; Shift: TShiftState); override;
    procedure KeyUp(var Key: Word; var KeyChar: Char; Shift: TShiftState); override;
  public
    constructor Create(AOwner: TComponent); override;
    destructor Destroy; override;

    { Queues a 3D scene preset for the next frame (code API; Reset rebuilds the arena directly) }
    procedure LoadPreset(APreset: TPowder3DPreset);

    { Clears the whole voxel box on the next frame }
    procedure ResetSimulation;

    function GetMaterialName(MatType: TMaterialType): string;

    property RealFPS: Integer read GetRealFPS;
    property SelectedMaterial: TMaterialType read FSelectedMaterial write SetSelectedMaterial;
    property BrushRadius: Integer read FBrushRadius write SetBrushRadius;
    property GroundLevel: Integer read FGroundLevel write SetGroundLevel;
    { Toolbar/sidebar side: True = right (default), False = left }
    property SidebarRight: Boolean read FSidebarRight write SetSidebarRight;
  end;

implementation

const
  { OpenGL constants (+ copy/pick extensions) }
  GL_COMPUTE_SHADER = $91B9;
  GL_COMPILE_STATUS = $8B81;
  GL_LINK_STATUS = $8B82;
  GL_SHADER_STORAGE_BARRIER_BIT = $2000;
  GL_SHADER_IMAGE_ACCESS_BARRIER_BIT = $0020;
  GL_TEXTURE_FETCH_BARRIER_BIT = $0008;
  GL_FALSE = 0;
  GL_SHADER_STORAGE_BUFFER = $90D2;
  GL_DYNAMIC_COPY = $88EA;
  GL_TEXTURE_2D = $0DE1;
  GL_RGBA8 = $8058;
  GL_BGRA = $80E1;
  GL_UNSIGNED_BYTE = $1401;
  GL_LINEAR = $2601;
  GL_TEXTURE_MIN_FILTER = $2801;
  GL_TEXTURE_MAG_FILTER = $2800;
  GL_TEXTURE_WRAP_S = $2802;
  GL_TEXTURE_WRAP_T = $2803;
  GL_CLAMP_TO_EDGE = $812F;
  GL_R32UI = $8234;              // 32-bit uint internal format (glClearBufferData)
  GL_RED_INTEGER = $8D94;        // texture format (single uint channel)
  GL_UNSIGNED_INT = $1405;        // texture type
  GL_WRITE_ONLY = $88B9;
  GL_READ_WRITE = $88BA;
  GL_READ_ONLY = $88B8;
  GL_TEXTURE_3D = $806F;
  GL_R8UI = $8232;              // R8UI texture internal format (heightmap/occupancy)
  GL_NEAREST = $2600;
  GL_PIXEL_PACK_BUFFER = $88EB;  // PBO target for async readback
  GL_STREAM_READ = $88E1;
  GL_MAP_READ_BIT = $0001;
  GL_COPY_READ_BUFFER = $8F36;   // glCopyBufferSubData sources
  GL_COPY_WRITE_BUFFER = $8F37;
{ GL error ids (only the ones the OOM fallback needs) }
  GL_NO_ERROR = 0;
  GL_INVALID_VALUE = $0501;
  GL_OUT_OF_MEMORY = $0505;
  { SSBO size limit queried via glGetInteger64v (GL_MAX_SHADER_STORAGE_BLOCK_SIZE) }
  GL_MAX_SHADER_STORAGE_BLOCK_SIZE = $90D0;


  CLAIM_NONE_VALUE = Cardinal($FFFFFFFF);
  SIDEBAR_WIDTH = 168.0;
  INFO_PANEL_MAX_W = 460.0;
  INFO_PANEL_MIN_W = 200.0;
  INFO_PANEL_H = 52.0;
  WGL_CONTEXT_MAJOR_VERSION_ARB = $2091;
  WGL_CONTEXT_MINOR_VERSION_ARB = $2092;
  WGL_CONTEXT_PROFILE_MASK_ARB = $9126;
  WGL_CONTEXT_CORE_PROFILE_BIT_ARB = $00000001;
  GL43_ATTRIBS: array[0..6] of Integer = (WGL_CONTEXT_MAJOR_VERSION_ARB, 4, WGL_CONTEXT_MINOR_VERSION_ARB, 3, WGL_CONTEXT_PROFILE_MASK_ARB, WGL_CONTEXT_CORE_PROFILE_BIT_ARB, 0);

  { Material toolbar: 17 buttons (mtEmpty == "Air" clears dynamic cells,
    mtEraser removes even solids). Order matches the layout. }
  MATERIAL_BUTTONS: array[0..16] of TMaterialButtonDef = (
    (Mat: TMaterialType.mtSand; Caption: 'Sand'; Swatch: $FFEDD583),
    (Mat: TMaterialType.mtWater; Caption: 'Water'; Swatch: $FF4080FF),
    (Mat: TMaterialType.mtOil; Caption: 'Oil'; Swatch: $FF7A5C2E),
    (Mat: TMaterialType.mtLava; Caption: 'Lava'; Swatch: $FFFF3300),
    (Mat: TMaterialType.mtAcid; Caption: 'Acid'; Swatch: $FFCCFF00),
    (Mat: TMaterialType.mtNitro; Caption: 'Nitro'; Swatch: $FF00FF66),
    (Mat: TMaterialType.mtSalt; Caption: 'Salt'; Swatch: $FFF2F5FF),
    (Mat: TMaterialType.mtPowder; Caption: 'Powder'; Swatch: $FF6E6E74),
    (Mat: TMaterialType.mtWall; Caption: 'Wall'; Swatch: $FF8C8C96),
    (Mat: TMaterialType.mtWood; Caption: 'Wood'; Swatch: $FF9A6238),
    (Mat: TMaterialType.mtPlant; Caption: 'Plant'; Swatch: $FF22B14C),
    (Mat: TMaterialType.mtIce; Caption: 'Ice'; Swatch: $FF99DDFF),
    (Mat: TMaterialType.mtFire; Caption: 'Fire'; Swatch: $FFFF6A22),
    (Mat: TMaterialType.mtSteam; Caption: 'Steam'; Swatch: $FFD6DAE2),
    (Mat: TMaterialType.mtTap; Caption: 'Tap'; Swatch: $FFFFF3B8),
    (Mat: TMaterialType.mtEraser; Caption: 'Erase'; Swatch: $FF44444E),
    (Mat: TMaterialType.mtEmpty; Caption: 'Air'; Swatch: $FF15151E));
  MATERIAL_BUTTON_COUNT = 17;

  MODE_CAPTIONS: array[0..3] of string = ('Build/RTS', 'Mortar', 'Heli', 'Only Build');

  { World size preset labels of the compact combo box (indices line up with
    WORLD_PRESETS; the flat families carry a low ground line). }
  WORLD_CAPTIONS: array[0..WORLD_PRESET_COUNT - 1] of string =
    ('96x48x96', '128x48x128', '128x64x128', '192x48x192',
     '256x64x256', '384x48x384', '512x64x512', '768x48x768',
     '768x64x768', '1024x48x1024', '1024x64x1024', '1280x48x1280',
     '1536x48x1536', '2048x48x2048');
  WORLD_HINTS: array[0..WORLD_PRESET_COUNT - 1] of string =
    ('compact iGPU', 'std flat', 'std', 'medium flat',
     'large', 'very large flat', 'huge RTX', 'ultra flat RTX',
     'ultra RTX', 'max flat RTX', 'max RTX', 'test 78.6M RTX',
     'test 113.2M RTX', 'test 201.3M RTX');
  { Visible rows of the open dropdown list (scrollable beyond that). }
  WORLD_COMBO_ROWS = 8;

  { Mortar charge row: index 0 keeps the real powder explosion, the others
    land a ball of the material (index -> TMaterialType ordinal). }
  CHARGE_CAPTIONS: array[0..BTN_CHARGE_COUNT - 1] of string =
    ('Blast', 'Sand', 'Water', 'Oil', 'Lava', 'Nitro');
  CHARGE_MATS: array[0..BTN_CHARGE_COUNT - 1] of Integer =
    (0, Ord(TMaterialType.mtSand), Ord(TMaterialType.mtWater),
     Ord(TMaterialType.mtOil), Ord(TMaterialType.mtLava),
     Ord(TMaterialType.mtNitro));

type
  PFNWGLCREATECONTEXTATTRIBSARBPROC = function(hDC: HDC; hShareContext: HGLRC; const attribList: PInteger): HGLRC; stdcall;
  PFNGLGETINTEGER64VPROC = procedure(pname: Cardinal; params: PInt64); stdcall;
  PFNGLCREATESHADERPROC = function(shaderType: Cardinal): Cardinal; stdcall;
  PFNGLSHADERSOURCEPROC = procedure(shader: Cardinal; count: Integer; str: PPAnsiChar; len: PInteger); stdcall;
  PFNGLCOMPILESHADERPROC = procedure(shader: Cardinal); stdcall;
  PFNGLDELETESHADERPROC = procedure(shader: Cardinal); stdcall;
  PFNGLGETSHADERIVPROC = procedure(shader: Cardinal; pname: Cardinal; params: PInteger); stdcall;
  PFNGLGETSHADERINFOLOGPROC = procedure(shader: Cardinal; bufSize: Integer; length: PInteger; infoLog: PAnsiChar); stdcall;
  PFNGLCREATEPROGRAMPROC = function: Cardinal; stdcall;
  PFNGLATTACHSHADERPROC = procedure(programObj: Cardinal; shader: Cardinal); stdcall;
  PFNGLLINKPROGRAMPROC = procedure(programObj: Cardinal); stdcall;
  PFNGLDELETEPROGRAMPROC = procedure(programObj: Cardinal); stdcall;
  PFNGLGETPROGRAMIVPROC = procedure(programObj: Cardinal; pname: Cardinal; params: PInteger); stdcall;
  PFNGLGETPROGRAMINFOLOGPROC = procedure(programObj: Cardinal; bufSize: Integer; length: PInteger; infoLog: PAnsiChar); stdcall;
  PFNGLUSEPROGRAMPROC = procedure(programObj: Cardinal); stdcall;
  PFNGLGETUNIFORMLOCATIONPROC = function(programObj: Cardinal; name: PAnsiChar): Integer; stdcall;
  PFNGLUNIFORM1FPROC = procedure(location: Integer; v: Single); stdcall;
  PFNGLUNIFORM2FPROC = procedure(location: Integer; x: Single; y: Single); stdcall;
  PFNGLUNIFORM3FPROC = procedure(location: Integer; x: Single; y: Single; z: Single); stdcall;
  PFNGLUNIFORM1IPROC = procedure(location: Integer; v: Integer); stdcall;
  PFNGLUNIFORM1UIPROC = procedure(location: Integer; v: Cardinal); stdcall;
  PFNGLCLEARBUFFERDATAPROC = procedure(target: Cardinal; internalformat: Cardinal; format: Cardinal; type_: Cardinal; data: Pointer); stdcall;
  PFNGLDISPATCHCOMPUTEPROC = procedure(num_groups_x, num_groups_y, num_groups_z: Cardinal); stdcall;
  PFNGLMEMORYBARRIERPROC = procedure(barriers: Cardinal); stdcall;
  PFNGLGENBUFFERSPROC = procedure(n: Integer; buffers: PCardinal); stdcall;
  PFNGLDELETEBUFFERSPROC = procedure(n: Integer; buffers: PCardinal); stdcall;
  PFNGLBINDBUFFERPROC = procedure(target: Cardinal; buffer: Cardinal); stdcall;
  PFNGLBUFFERDATAPROC = procedure(target: Cardinal; size: NativeInt; data: Pointer; usage: Cardinal); stdcall;
  PFNGLCOPYBUFFERSUBDATAPROC = procedure(readTarget, writeTarget: Cardinal; readOffset, writeOffset, size: NativeInt); stdcall;
  PFNGLMAPBUFFERRANGEPROC = function(target: Cardinal; offset: NativeInt; length: NativeInt; access: Cardinal): Pointer; stdcall;
  PFNGLUNMAPBUFFERPROC = function(target: Cardinal): ByteBool; stdcall;
  PFNGLBINDBUFFERBASEPROC = procedure(target: Cardinal; index: Cardinal; buffer: Cardinal); stdcall;
  PFNGLTEXSTORAGE2DPROC = procedure(target: Cardinal; levels: Integer; internalformat: Cardinal; width, height: Integer); stdcall;
  PFNGLTEXSTORAGE3DPROC = procedure(target: Cardinal; levels: Integer; internalformat: Cardinal; width, height, depth: Integer); stdcall;
  PFNGLUNIFORM3IPROC = procedure(location: Integer; x, y, z: Integer); stdcall;
  PFNGLBINDIMAGETEXTUREPROC = procedure(unit_: Cardinal; texture: Cardinal; level: Integer; layered: Byte; layer: Integer; access: Cardinal; format: Cardinal); stdcall;

function wglGetProcAddress(name: PAnsiChar): Pointer; stdcall; external 'opengl32.dll';

function wglCreateContext(hdc: hdc): HGLRC; stdcall; external 'opengl32.dll';

function wglDeleteContext(hglrc: hglrc): BOOL; stdcall; external 'opengl32.dll';

function wglMakeCurrent(hdc: hdc; hglrc: hglrc): BOOL; stdcall; external 'opengl32.dll';

function glGetError: Cardinal; stdcall; external 'opengl32.dll';

procedure glGenTextures(n: Integer; textures: PCardinal); stdcall; external 'opengl32.dll';

procedure glDeleteTextures(n: Integer; textures: PCardinal); stdcall; external 'opengl32.dll';

procedure glBindTexture(target: Cardinal; texture: Cardinal); stdcall; external 'opengl32.dll';

procedure glTexParameteri(target: Cardinal; pname: Cardinal; param: Integer); stdcall; external 'opengl32.dll';

procedure glGetTexImage(target: Cardinal; level: Integer; format: Cardinal; type_: Cardinal; pixels: Pointer); stdcall; external 'opengl32.dll';

// glActiveTexture (OpenGL 1.3): on some
// Windows systems the static opengl32.dll import does NOT expose this entry
// point at load time (the DLL forwards it via the ICD, which isn't present
// until a context is current). Resolve it dynamically: first try
// wglGetProcAddress (works for GL >= 1.2 entry points once a context is
// current), then fall back to LoadLibrary+GetProcAddress on opengl32.dll
// itself (some drivers only expose it through the DLL, not through
// wglGetProcAddress).
type
  PFNGLACTIVETEXTUREPROC = procedure(texture: Cardinal); stdcall;

var
  glCreateShader: PFNGLCREATESHADERPROC;
  glShaderSource: PFNGLSHADERSOURCEPROC;
  glCompileShader: PFNGLCOMPILESHADERPROC;
  glDeleteShader: PFNGLDELETESHADERPROC;
  glGetShaderiv: PFNGLGETSHADERIVPROC;
  glGetShaderInfoLog: PFNGLGETSHADERINFOLOGPROC;
  glCreateProgram: PFNGLCREATEPROGRAMPROC;
  glAttachShader: PFNGLATTACHSHADERPROC;
  glLinkProgram: PFNGLLINKPROGRAMPROC;
  glDeleteProgram: PFNGLDELETEPROGRAMPROC;
  glGetProgramiv: PFNGLGETPROGRAMIVPROC;
  glGetProgramInfoLog: PFNGLGETPROGRAMINFOLOGPROC;
  glUseProgram: PFNGLUSEPROGRAMPROC;
  glGetUniformLocation: PFNGLGETUNIFORMLOCATIONPROC;
  glUniform1f: PFNGLUNIFORM1FPROC;
  glUniform2f: PFNGLUNIFORM2FPROC;
  glUniform3f: PFNGLUNIFORM3FPROC;
  glUniform1i: PFNGLUNIFORM1IPROC;
  glUniform1ui: PFNGLUNIFORM1UIPROC;
  glClearBufferData: PFNGLCLEARBUFFERDATAPROC;
  glDispatchCompute: PFNGLDISPATCHCOMPUTEPROC;
  glMemoryBarrier: PFNGLMEMORYBARRIERPROC;
  glGenBuffers: PFNGLGENBUFFERSPROC;
  glDeleteBuffers: PFNGLDELETEBUFFERSPROC;
  glBindBuffer: PFNGLBINDBUFFERPROC;
  glBufferData: PFNGLBUFFERDATAPROC;
  glCopyBufferSubData: PFNGLCOPYBUFFERSUBDATAPROC;
  glMapBufferRange: PFNGLMAPBUFFERRANGEPROC;
  glUnmapBuffer: PFNGLUNMAPBUFFERPROC;
  glBindBufferBase: PFNGLBINDBUFFERBASEPROC;
  glTexStorage2D: PFNGLTEXSTORAGE2DPROC;
  glTexStorage3D: PFNGLTEXSTORAGE3DPROC;
  glUniform3i: PFNGLUNIFORM3IPROC;
  glBindImageTexture: PFNGLBINDIMAGETEXTUREPROC;
  glActiveTexture: PFNGLACTIVETEXTUREPROC;
  glGetInteger64v: PFNGLGETINTEGER64VPROC;

{ Small math helpers (kept local to avoid depending on System.Math.Vector) }


function IsLightColor(C: TAlphaColor): Boolean;
var
  R, G, B: Integer;
begin
  R := (C shr 16) and $FF;
  G := (C shr 8) and $FF;
  B := C and $FF;
  Result := (R + G + B) > 450; // average luminance > 150
end;

function ComputeInfoRect(W, H: Single; ASideRight: Boolean): TRectF;
var
  MaxW, InfoW, InfoX: Single;
begin
  MaxW := W - SIDEBAR_WIDTH - 32;
  InfoW := MaxW;
  if InfoW > INFO_PANEL_MAX_W then
    InfoW := INFO_PANEL_MAX_W;
  if InfoW < INFO_PANEL_MIN_W then
    InfoW := INFO_PANEL_MIN_W;
  if ASideRight then
    InfoX := 8
  else
    InfoX := 8 + SIDEBAR_WIDTH + 10;
  Result := RectF(InfoX, 6, InfoX + InfoW, 6 + INFO_PANEL_H);
end;

function ClampI(Value, Lo, Hi: Integer): Integer;
begin
  if Value < Lo then
    Result := Lo
  else if Value > Hi then
    Result := Hi
  else
    Result := Value;
end;

function ClampF(Value, Lo, Hi: Single): Single;
begin
  if Value < Lo then
    Result := Lo
  else if Value > Hi then
    Result := Hi
  else
    Result := Value;
end;

{ Deterministic arena RNG: the terrain variant of every arena rebuild
  comes from this worker-thread-owned LCG - System.Random is not thread-safe
  and the layout must be reproducible for a given seed. }
var
  ArenaSeedState: Cardinal = $9E3779B9;

function ArenaRandom(N: Integer): Integer;
begin
  if N <= 0 then
    Exit(0);
  ArenaSeedState := ArenaSeedState * 1664525 + 1013904223;
  Result := (ArenaSeedState shr 16) mod Cardinal(N);
end;

function VecCross(const A, B: TVec3): TVec3;
begin
  Result.X := A.Y * B.Z - A.Z * B.Y;
  Result.Y := A.Z * B.X - A.X * B.Z;
  Result.Z := A.X * B.Y - A.Y * B.X;
end;

function VecDot(const A, B: TVec3): Single;
begin
  Result := A.X * B.X + A.Y * B.Y + A.Z * B.Z;
end;

function VecLen(const A: TVec3): Single;
begin
  Result := Sqrt(VecDot(A, A));
end;

function VecNormalize(const A: TVec3): TVec3;
var
  L: Single;
begin
  L := VecLen(A);
  if L < 0.000001 then
  begin
    Result.X := 0;
    Result.Y := 1;
    Result.Z := 0;
  end
  else
  begin
    Result.X := A.X / L;
    Result.Y := A.Y / L;
    Result.Z := A.Z / L;
  end;
end;

function CompileComputeShader(const Src: AnsiString): Cardinal;
var
  Shader: Cardinal;
  P: PAnsiChar;
  L, Ok: Integer;
  Log: array[0..2047] of AnsiChar;
begin
  Shader := glCreateShader(GL_COMPUTE_SHADER);
  P := PAnsiChar(Src);
  L := Length(Src);
  glShaderSource(Shader, 1, @P, @L);
  glCompileShader(Shader);
  glGetShaderiv(Shader, GL_COMPILE_STATUS, @Ok);
  if Ok = GL_FALSE then
  begin
    FillChar(Log, SizeOf(Log), 0);
    glGetShaderInfoLog(Shader, SizeOf(Log), nil, Log);
    glDeleteShader(Shader);
    raise Exception.Create('Compute Compile Error: ' + string(Log));
  end;
  Result := glCreateProgram();
  glAttachShader(Result, Shader);
  glLinkProgram(Result);
  glDeleteShader(Shader);
  glGetProgramiv(Result, GL_LINK_STATUS, @Ok);
  if Ok = GL_FALSE then
  begin
    FillChar(Log, SizeOf(Log), 0);
    glGetProgramInfoLog(Result, SizeOf(Log), nil, Log);
    glDeleteProgram(Result);
    raise Exception.Create('Program Link Error: ' + string(Log));
  end;
end;

{ TSkiaCatlingCommando3D }

constructor TSkiaCatlingCommando3D.Create(AOwner: TComponent);
begin
  inherited;
  FParamLock := TCriticalSection.Create;
  HitTest := True;
  CanFocus := True;

  FSelectedMaterial := TMaterialType.mtSand;
  FBrushRadius := 3;
  FGroundLevel := 0;
  FSidebarRight := True;
  FYaw := -0.62;
  FPitch := 0.42;
  FDist := 2.75;
  FTargetX := 0;
  FTargetY := 0;
  FTargetZ := 0;

  FVoxels[0] := 0;
  FVoxels[1] := 0;
  FPlanBuf := 0;
  FClaimBuf := 0;
  FCmdBuf := 0;
  FBlastQueue[0] := 0;
  FBlastQueue[1] := 0;
  FPickBuf := 0;
  FPickPBOs[0] := 0;
  FPickPBOs[1] := 0;
  FGridIndex := 0;
  FBlastIndex := 0;
  FFrame := 0;
  FCmdCount := 0;

  FOutputTex := 0;
  FTexWidth := 0;
  FTexHeight := 0;
  FPBOs[0] := 0;
  FPBOs[1] := 0;
  FPBOSize := 0;
  FPBOIndex := 0;
  FPBOHasData := False;

  FPickHasData := False;
  FPickIndex := 0;
  FPickMode := 0;
  FPickX := 0;
  FPickY := 0;
  FPickZ := 0;
  FPickNX := 0;
  FPickNY := 1;
  FPickNZ := 0;
  FPickGX := 0;
  FPickGZ := 0;

  FViewW := 0;
  FViewH := 0;
  FGPUFrameCount := 0;
  FOverUI := True;
  FGPULastTime := 0;
  FGPURealFPS := 0;

  // ---- Sandbox battle extension ------------------------------------------
  FGridPreset := DEFAULT_GRID_PRESET;
  FGridX := WORLD_PRESETS[DEFAULT_GRID_PRESET][0];
  FGridY := WORLD_PRESETS[DEFAULT_GRID_PRESET][1];
  FGridZ := WORLD_PRESETS[DEFAULT_GRID_PRESET][2];
  FWorkX := FGridX div 4;
  FWorkY := FGridY div 4;
  FWorkZ := FGridZ div 4;
  FBoxMinX := -FGridX * 0.5 * VOXEL_WORLD;
  FBoxMinY := -FGridY * 0.5 * VOXEL_WORLD;
  FBoxMinZ := -FGridZ * 0.5 * VOXEL_WORLD;
  FBoxMaxX := FGridX * 0.5 * VOXEL_WORLD;
  FBoxMaxY := FGridY * 0.5 * VOXEL_WORLD;
  FBoxMaxZ := FGridZ * 0.5 * VOXEL_WORLD;
  FLastFrameTime := 0;
  FTickAccum := 0;
  FGame := TSandboxGame.Create;
  FMode := sbmBuild;
  FSharedSelCount := 0;
  FPendingGameMode := -1;
  // The first simulation tick applies the default world preset, which creates
  // the heightmap + occupancy textures and queues the arena.
  FPendingWorldSize := DEFAULT_GRID_PRESET;
  FPendingSpawnUnit := 0;
  FPendingMoveOrder := False;
  FPendingMoveX := -1;
  FPendingMoveZ := -1;
  FPendingMortar := False;
  FPendingRocket := False;
  FPendingDeselect := False;
  FPendingSelectClick := False;
  FPendingDigRelease := False;   // no dig release pending
  FDigStartMode := 0;            // ... and no captured start point
  FDigStartPX := 0;
  FDigStartPY := 0;
  FDigStartPZ := 0;
  FDigStartGX := 0;
  FDigStartGZ := 0;
  FDigDragUI := False;
  FSharedPickMode := 0;          // published pick starts invalid
  FSharedPickX := 0;
  FSharedPickY := 0;
  FSharedPickZ := 0;
  FSharedPickGX := 0;
  FSharedPickGZ := 0;
  FPendingMortarCharge := -1;
  FillChar(FKeys, SizeOf(FKeys), 0);
  FSelectDrag := False;
  FSelectMoved := 0;
  FSelectTool := False;
  FMortarCharge := 0;      // Blast is the default mortar charge
  FSelectX0 := 0;
  FSelectY0 := 0;
  FSelectX1 := 0;
  FSelectY1 := 0;
  FOrbitMoved := 0;
  // direct control + culling state
  FPendingControlToggle := False;
  FControlledActive := False;
  FPendingControlFire := False;
  FPendingControlDig := False;
  FChaseYaw := 0;
  FMaxActiveY := 24;
  FTMax := 320.0;
  FSdfUnitBuf := 0;
  FSdfUnitCount := 0;
  FFxBuf := 0;   // FX SSBO created in InitOffscreenGL
  FHeightTex := 0;
  FSurfaceTex := 0;
  FOccTex := 0;
  FHeightPBOs[0] := 0;
  FHeightPBOs[1] := 0;
  FSurfPBOs[0] := 0;
  FSurfPBOs[1] := 0;
  FHeightPBOIndex := 0;
  FSurfPBOIndex := 0;
  FHeightHasData := False;
  FSurfHasData := False;
  FHeightValid := False;
  FMinimapImage := nil;
  FMinimapDirty := True;
  FWorldComboOpen := False;
  FWorldComboScroll := 0;
  FArenaSeed := -1;   // -1 = draw a fresh random terrain variant each rebuild
  FHeightProgram := 0;
  FOccProgram := 0;
  FUnitsProgram := 0;
  FLocCmd_Grid := 0;
  FLocDet_Grid := 0;
  FLocPlan_Grid := 0;
  FLocPhys_Grid := 0;
  FLocR_Grid := 0;
  FLocHeight_Grid := 0;
  FLocOcc_Grid := 0;
  FLocUnits_Grid := 0;
  FLocUnits_Start := 0;
  FLocUnits_Count := 0;
  FLocUnits_Phase := 0;
  FCpuBlastBuf := 0;
  FUnitStampBuf := 0;
  FCpuBlastData[0] := 0;
  FStampData[0] := 0;
  FStampData[1] := 0;
  FillChar(FCamEye, SizeOf(FCamEye), 0);
  FillChar(FCamFwd, SizeOf(FCamFwd), 0);
  FillChar(FCamRight, SizeOf(FCamRight), 0);
  FillChar(FCamUp, SizeOf(FCamUp), 0);
  FCamTanX := 0;
  FCamTanY := 0;

  // Auto-load the battle arena so the control starts as a playable sandbox
  // skirmish the moment it is dropped on a form with Active := True.
  FPendingPreset := 1 + Ord(TPowder3DPreset.pdArena);
end;

destructor TSkiaCatlingCommando3D.Destroy;
begin
  // inherited first: stops the render thread before we release the GL context
  inherited;
  CleanupOffscreenGL;
  FreeAndNil(FGame);
  FParamLock.Free;
end;

function TSkiaCatlingCommando3D.GetRealFPS: Integer;
begin
  if Active and (FGPURealFPS > 0) then
    Result := FGPURealFPS
  else
    Result := inherited RealFPS;
end;

procedure TSkiaCatlingCommando3D.SetSelectedMaterial(Value: TMaterialType);
begin
  FParamLock.Acquire;
  try
    FSelectedMaterial := Value;
  finally
    FParamLock.Release;
  end;
end;

procedure TSkiaCatlingCommando3D.SetBrushRadius(Value: Integer);
begin
  FParamLock.Acquire;
  try
    FBrushRadius := ClampI(Value, 1, 10);
  finally
    FParamLock.Release;
  end;
end;

procedure TSkiaCatlingCommando3D.SetGroundLevel(Value: Integer);
begin
  FParamLock.Acquire;
  try
    FGroundLevel := ClampI(Value, 0, FGridY - 1);
  finally
    FParamLock.Release;
  end;
end;

procedure TSkiaCatlingCommando3D.SetSidebarRight(Value: Boolean);
begin
  FParamLock.Acquire;
  try
    FSidebarRight := Value;
  finally
    FParamLock.Release;
  end;
end;

procedure TSkiaCatlingCommando3D.LoadPreset(APreset: TPowder3DPreset);
begin
  FParamLock.Acquire;
  try
    FPendingPreset := 1 + Ord(APreset);
  finally
    FParamLock.Release;
  end;
end;

procedure TSkiaCatlingCommando3D.ResetSimulation;
begin
  FParamLock.Acquire;
  try
    FPendingClear := True;
  finally
    FParamLock.Release;
  end;
end;

function TSkiaCatlingCommando3D.GetMaterialName(MatType: TMaterialType): string;
begin
  case MatType of
    TMaterialType.mtEmpty:
      Result := 'Air';
    TMaterialType.mtSand:
      Result := 'Sand';
    TMaterialType.mtWater:
      Result := 'Water';
    TMaterialType.mtWall:
      Result := 'Wall';
    TMaterialType.mtWood:
      Result := 'Wood';
    TMaterialType.mtFire:
      Result := 'Fire';
    TMaterialType.mtPowder:
      Result := 'Gunpowder';
    TMaterialType.mtNitro:
      Result := 'Nitro';
    TMaterialType.mtTap:
      Result := 'Tap';
    TMaterialType.mtEraser:
      Result := 'Eraser';
    TMaterialType.mtOil:
      Result := 'Oil';
    TMaterialType.mtLava:
      Result := 'Lava';
    TMaterialType.mtSteam:
      Result := 'Steam';
    TMaterialType.mtAcid:
      Result := 'Acid';
    TMaterialType.mtSalt:
      Result := 'Salt';
    TMaterialType.mtPlant:
      Result := 'Plant';
    TMaterialType.mtIce:
      Result := 'Ice';
  else
    Result := 'Unknown';
  end;
end;

function TSkiaCatlingCommando3D.InitOffscreenGL: Boolean;
var
  PFD: TPixelFormatDescriptor;
  PF: Integer;
  TempCtx: hglrc;
  wglCreateContextAttribsARB: PFNWGLCREATECONTEXTATTRIBSARBPROC;
  ZeroVal: Cardinal;
begin
  if FGLInitialized then
    Exit(True);
  if FGLFailed then
    Exit(False);
  try
    FDummyWnd := CreateWindowEx(0, 'STATIC', 'SkiaGLPowder3DDummy', WS_POPUP, 0, 0, 16, 16, 0, 0, HInstance, nil);
    if FDummyWnd = 0 then
      raise Exception.Create('CreateWindowEx failed');
    FDummyDC := GetDC(FDummyWnd);
    FillChar(PFD, SizeOf(PFD), 0);
    PFD.nSize := SizeOf(PFD);
    PFD.nVersion := 1;
    PFD.dwFlags := PFD_DRAW_TO_WINDOW or PFD_SUPPORT_OPENGL or PFD_DOUBLEBUFFER;
    PFD.iPixelType := PFD_TYPE_RGBA;
    PFD.cColorBits := 32;
    PF := ChoosePixelFormat(FDummyDC, @PFD);
    SetPixelFormat(FDummyDC, PF, @PFD);
    TempCtx := wglCreateContext(FDummyDC);
    wglMakeCurrent(FDummyDC, TempCtx);
    wglCreateContextAttribsARB := wglGetProcAddress('wglCreateContextAttribsARB');
    if Assigned(wglCreateContextAttribsARB) then
    begin
      FGLContext := wglCreateContextAttribsARB(FDummyDC, 0, @GL43_ATTRIBS);
      wglMakeCurrent(0, 0);
      wglDeleteContext(TempCtx);
      wglMakeCurrent(FDummyDC, FGLContext);
    end
    else
      FGLContext := TempCtx;
    glCreateShader := wglGetProcAddress('glCreateShader');
    glShaderSource := wglGetProcAddress('glShaderSource');
    glCompileShader := wglGetProcAddress('glCompileShader');
    glDeleteShader := wglGetProcAddress('glDeleteShader');
    glGetShaderiv := wglGetProcAddress('glGetShaderiv');
    glGetShaderInfoLog := wglGetProcAddress('glGetShaderInfoLog');
    glCreateProgram := wglGetProcAddress('glCreateProgram');
    glAttachShader := wglGetProcAddress('glAttachShader');
    glLinkProgram := wglGetProcAddress('glLinkProgram');
    glDeleteProgram := wglGetProcAddress('glDeleteProgram');
    glGetProgramiv := wglGetProcAddress('glGetProgramiv');
    glGetProgramInfoLog := wglGetProcAddress('glGetProgramInfoLog');
    glUseProgram := wglGetProcAddress('glUseProgram');
    glGetUniformLocation := wglGetProcAddress('glGetUniformLocation');
    glUniform1f := wglGetProcAddress('glUniform1f');
    glUniform2f := wglGetProcAddress('glUniform2f');
    glUniform3f := wglGetProcAddress('glUniform3f');
    glUniform1i := wglGetProcAddress('glUniform1i');
    glUniform1ui := wglGetProcAddress('glUniform1ui');
    glClearBufferData := wglGetProcAddress('glClearBufferData');
    glDispatchCompute := wglGetProcAddress('glDispatchCompute');
    glMemoryBarrier := wglGetProcAddress('glMemoryBarrier');
    glGenBuffers := wglGetProcAddress('glGenBuffers');
    glDeleteBuffers := wglGetProcAddress('glDeleteBuffers');
    glBindBuffer := wglGetProcAddress('glBindBuffer');
    glBufferData := wglGetProcAddress('glBufferData');
    glCopyBufferSubData := wglGetProcAddress('glCopyBufferSubData');
    glMapBufferRange := wglGetProcAddress('glMapBufferRange');
    glUnmapBuffer := wglGetProcAddress('glUnmapBuffer');
    glBindBufferBase := wglGetProcAddress('glBindBufferBase');
    glTexStorage2D := wglGetProcAddress('glTexStorage2D');
    glTexStorage3D := wglGetProcAddress('glTexStorage3D');
    glUniform3i := wglGetProcAddress('glUniform3i');
    glBindImageTexture := wglGetProcAddress('glBindImageTexture');
    // glActiveTexture (GL 1.3): try wglGetProcAddress first; some drivers only
    // expose it via the opengl32.dll export table, so fall back to
    // LoadLibrary+GetProcAddress if wglGetProcAddress returns nil.
    glActiveTexture := wglGetProcAddress('glActiveTexture');
    if not Assigned(glActiveTexture) then
      glActiveTexture := GetProcAddress(LoadLibrary('opengl32.dll'), 'glActiveTexture');
    // glGetInteger64v (GL 3.0+): optional loader for the SSBO size limit query
    glGetInteger64v := wglGetProcAddress('glGetInteger64v');
    if not Assigned(glDispatchCompute) or not Assigned(glBindImageTexture) then
      raise Exception.Create('OpenGL 4.3 Compute Shader nicht unterstuetzt');
    if not Assigned(glMapBufferRange) or not Assigned(glUnmapBuffer) then
      raise Exception.Create('OpenGL PBO (glMapBufferRange) nicht unterstuetzt');
    if not Assigned(glActiveTexture) then
      raise Exception.Create('glActiveTexture nicht unterstuetzt (OpenGL 1.3 erforderlich)');
    if not Assigned(glUniform1ui) then
      raise Exception.Create('glUniform1ui nicht unterstuetzt (OpenGL 3.0 erforderlich)');
    if not Assigned(glClearBufferData) then
      raise Exception.Create('glClearBufferData nicht unterstuetzt (OpenGL 4.3 erforderlich)');
    if not Assigned(glCopyBufferSubData) then
      raise Exception.Create('glCopyBufferSubData nicht unterstuetzt (OpenGL 3.1 erforderlich)');
    if not Assigned(glTexStorage2D) then
      raise Exception.Create('glTexStorage2D nicht unterstuetzt (OpenGL 4.2 erforderlich)');
    if not Assigned(glTexStorage3D) then
      raise Exception.Create('glTexStorage3D nicht unterstuetzt (OpenGL 4.2 erforderlich)');
    if not Assigned(glUniform3i) then
      raise Exception.Create('glUniform3i nicht unterstuetzt');

    // ---- Compile the five compute passes ---------------------------------
    FCmdProgram := CompileComputeShader(SRC_COMMANDS);
    FDetonateProgram := CompileComputeShader(SRC_DETONATE);
    FPlanProgram := CompileComputeShader(SRC_PLAN);
    FPhysProgram := CompileComputeShader(SRC_PHYSICS);
    FRenderProgram := CompileComputeShader(SRC_RENDER);
    FHeightProgram := CompileComputeShader(SRC_HEIGHTMAP);
    FOccProgram := CompileComputeShader(SRC_OCCUPANCY);
    FUnitsProgram := CompileComputeShader(SRC_UNITS);
    FLocCmd_Frame := glGetUniformLocation(FCmdProgram, 'uFrame');
    FLocCmd_Count := glGetUniformLocation(FCmdProgram, 'uCmdCount');
    FLocCmd_Grid := glGetUniformLocation(FCmdProgram, 'uGridDim');
    FLocDet_Frame := glGetUniformLocation(FDetonateProgram, 'uFrame');
    FLocDet_Grid := glGetUniformLocation(FDetonateProgram, 'uGridDim');
    FLocPlan_Frame := glGetUniformLocation(FPlanProgram, 'uFrame');
    FLocPlan_Grid := glGetUniformLocation(FPlanProgram, 'uGridDim');
    FLocPhys_Frame := glGetUniformLocation(FPhysProgram, 'uFrame');
    FLocPhys_Grid := glGetUniformLocation(FPhysProgram, 'uGridDim');
    FLocR_Res := glGetUniformLocation(FRenderProgram, 'uRes');
    FLocR_CamPos := glGetUniformLocation(FRenderProgram, 'uCamPos');
    FLocR_CamFwd := glGetUniformLocation(FRenderProgram, 'uCamFwd');
    FLocR_CamRight := glGetUniformLocation(FRenderProgram, 'uCamRight');
    FLocR_CamUp := glGetUniformLocation(FRenderProgram, 'uCamUp');
    FLocR_TanFov := glGetUniformLocation(FRenderProgram, 'uTanFov');
    FLocR_Time := glGetUniformLocation(FRenderProgram, 'uTime');
    FLocR_GroundY := glGetUniformLocation(FRenderProgram, 'uGroundY');
    FLocR_MousePix := glGetUniformLocation(FRenderProgram, 'uMousePix');
    FLocR_PickActive := glGetUniformLocation(FRenderProgram, 'uPickActive');
    FLocR_CursorPos := glGetUniformLocation(FRenderProgram, 'uCursorPos');
    FLocR_CursorRadius := glGetUniformLocation(FRenderProgram, 'uCursorRadius');
    FLocR_CursorVisible := glGetUniformLocation(FRenderProgram, 'uCursorVisible');
    FLocR_Grid := glGetUniformLocation(FRenderProgram, 'uGridDim');
    // ray clip height of the active-region bounding box
    FLocR_MaxActiveY := glGetUniformLocation(FRenderProgram, 'uMaxActiveY');
    FLocR_TMax := glGetUniformLocation(FRenderProgram, 'uTMax');
    FLocR_UnitCount := glGetUniformLocation(FRenderProgram, 'uUnitCount');
    FLocHeight_Grid := glGetUniformLocation(FHeightProgram, 'uGridDim');
    FLocOcc_Grid := glGetUniformLocation(FOccProgram, 'uGridDim');
    FLocUnits_Grid := glGetUniformLocation(FUnitsProgram, 'uGridDim');
    FLocUnits_Start := glGetUniformLocation(FUnitsProgram, 'uStampStart');
    FLocUnits_Count := glGetUniformLocation(FUnitsProgram, 'uStampCount');
    FLocUnits_Phase := glGetUniformLocation(FUnitsProgram, 'uStampPhase');

    // ---- Create the GPU buffers -------------------------------------------
    // Ping-pong voxel SSBOs: one uint32 per voxel, zeroed = MAT_EMPTY.
    // Allocated for the ACTIVE world preset (Int64 byte sizes - a
    // 2048x48x2048 test world needs ~786 MB per buffer, which still fits
    // 64-bit size types but must never be multiplied in 32-bit
    // intermediates); ApplyWorldSize reallocates them cleanly on every
    // preset switch (with the OOM fallback). The active region is
    // addressed through the uGridDim uniform.
    ZeroVal := 0;
    if not CreateZeroSSBO(FVoxels[0], NativeInt(Int64(FGridX) * FGridY * FGridZ * 4), ZeroVal) then
      raise Exception.Create('Voxel SSBO 0 allocation failed (VRAM?)');
    if not CreateZeroSSBO(FVoxels[1], NativeInt(Int64(FGridX) * FGridY * FGridZ * 4), ZeroVal) then
      raise Exception.Create('Voxel SSBO 1 allocation failed (VRAM?)');
    if not CreateZeroSSBO(FPlanBuf, NativeInt(Int64(FGridX) * FGridY * FGridZ * 4), ZeroVal) then
      raise Exception.Create('Plan SSBO allocation failed (VRAM?)');
    if not CreateZeroSSBO(FClaimBuf, NativeInt(Int64(FGridX) * FGridY * FGridZ * 4), CLAIM_NONE_VALUE) then
      raise Exception.Create('Claim SSBO allocation failed (VRAM?)');
    CreateZeroSSBO(FBlastQueue[0], BLAST_QUEUE_UINTS * 4, ZeroVal);
    CreateZeroSSBO(FBlastQueue[1], BLAST_QUEUE_UINTS * 4, ZeroVal);
    CreateZeroSSBO(FPickBuf, PICK_DATA_BYTES, ZeroVal);

    // CPU blast queue of the game layer (binding 8) + unit voxel stamps
    // (binding 9), both re-uploaded every simulation tick.
    glGenBuffers(1, @FCpuBlastBuf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, FCpuBlastBuf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, NativeInt((1 + MAX_CPU_BLASTS * 3) * 4), nil, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, FCpuBlastBuf);
    glGenBuffers(1, @FUnitStampBuf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, FUnitStampBuf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, NativeInt((2 + MAX_UNIT_STAMPS * 4) * 4), nil, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 9, FUnitStampBuf);
    // SDF unit render buffer (12-float records)
    glGenBuffers(1, @FSdfUnitBuf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, FSdfUnitBuf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, NativeInt(MAX_SDF_UNITS * SDF_UNIT_FLOATS * 4), nil, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 10, FSdfUnitBuf);
    // FX render buffer - track marks + dust puffs
    glGenBuffers(1, @FFxBuf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, FFxBuf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, FX_FLOATS * 4, nil, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 11, FFxBuf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    // Command upload buffer (CPU writes, GPU reads)
    glGenBuffers(1, @FCmdBuf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, FCmdBuf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, NativeInt(MAX_COMMANDS * CMD_FIELD_COUNT * 4), nil, GL_DYNAMIC_COPY);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    // Pick readback PBO ping-pong (tiny 32-byte transfers)
    glGenBuffers(2, @FPickPBOs[0]);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, FPickPBOs[0]);
    glBufferData(GL_PIXEL_PACK_BUFFER, PICK_DATA_BYTES, nil, GL_STREAM_READ);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, FPickPBOs[1]);
    glBufferData(GL_PIXEL_PACK_BUFFER, PICK_DATA_BYTES, nil, GL_STREAM_READ);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);

    FGLInitialized := True;
    Result := True;
  except
    on E: Exception do
    begin
      FErrorMsg := E.Message;
      FGLFailed := True;
      Result := False;
    end;
  end;
end;

{ Allocates a zero-filled SSBO of SizeBytes and clears it on the GPU.
  OOM safety: after glBufferData the error flag is checked - when the driver
  reports GL_OUT_OF_MEMORY (VRAM exhausted) or GL_INVALID_VALUE (size
  beyond GL_MAX_SHADER_STORAGE_BLOCK_SIZE / driver limit) the buffer is
  deleted again and False is returned so the caller can fall back to the
  previous world preset instead of crashing or rendering garbage. }
function TSkiaCatlingCommando3D.CreateZeroSSBO(var Buf: Cardinal; SizeBytes: NativeInt;
  ClearValue: Cardinal): Boolean;
var
  Err: Cardinal;
begin
  Result := False;
  glGetError; // clear any stale error before the allocation
  glGenBuffers(1, @Buf);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, Buf);
  glBufferData(GL_SHADER_STORAGE_BUFFER, SizeBytes, nil, GL_DYNAMIC_COPY);
  Err := glGetError;
  if (Err = GL_OUT_OF_MEMORY) or (Err = GL_INVALID_VALUE) then
  begin
    // allocation rejected: delete the (possibly half-created) buffer again
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    glDeleteBuffers(1, @Buf);
    Buf := 0;
    Exit(False);
  end;
  // Zero-CPU initialization on the GPU (takes only
  // milliseconds even for multi-megabyte buffers).
  glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, @ClearValue);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
  glGetError; // swallow benign errors of the clear (buffer is allocated)
  Result := True;
end;

procedure TSkiaCatlingCommando3D.CleanupOffscreenGL;
begin
  if FGLContext <> 0 then
  begin
    try
      if (FDummyDC <> 0) and wglMakeCurrent(FDummyDC, FGLContext) then
      begin
        if FCmdProgram <> 0 then
          glDeleteProgram(FCmdProgram);
        if FDetonateProgram <> 0 then
          glDeleteProgram(FDetonateProgram);
        if FPlanProgram <> 0 then
          glDeleteProgram(FPlanProgram);
        if FPhysProgram <> 0 then
          glDeleteProgram(FPhysProgram);
        if FRenderProgram <> 0 then
          glDeleteProgram(FRenderProgram);
        if FHeightProgram <> 0 then
          glDeleteProgram(FHeightProgram);
        if FOccProgram <> 0 then
          glDeleteProgram(FOccProgram);
        if FUnitsProgram <> 0 then
          glDeleteProgram(FUnitsProgram);
        if FVoxels[0] <> 0 then
          glDeleteBuffers(1, @FVoxels[0]);
        if FVoxels[1] <> 0 then
          glDeleteBuffers(1, @FVoxels[1]);
        if FPlanBuf <> 0 then
          glDeleteBuffers(1, @FPlanBuf);
        if FClaimBuf <> 0 then
          glDeleteBuffers(1, @FClaimBuf);
        if FCmdBuf <> 0 then
          glDeleteBuffers(1, @FCmdBuf);
        if (FBlastQueue[0] <> 0) or (FBlastQueue[1] <> 0) then
          glDeleteBuffers(2, @FBlastQueue[0]);
        if FPickBuf <> 0 then
          glDeleteBuffers(1, @FPickBuf);
        if (FPickPBOs[0] <> 0) or (FPickPBOs[1] <> 0) then
          glDeleteBuffers(2, @FPickPBOs[0]);
        if FCpuBlastBuf <> 0 then
          glDeleteBuffers(1, @FCpuBlastBuf);
        if FUnitStampBuf <> 0 then
          glDeleteBuffers(1, @FUnitStampBuf);
        if FSdfUnitBuf <> 0 then
          glDeleteBuffers(1, @FSdfUnitBuf);
        if FFxBuf <> 0 then
          glDeleteBuffers(1, @FFxBuf);
        if FHeightTex <> 0 then
          glDeleteTextures(1, @FHeightTex);
        if FSurfaceTex <> 0 then
          glDeleteTextures(1, @FSurfaceTex);
        if FOccTex <> 0 then
          glDeleteTextures(1, @FOccTex);
        if (FHeightPBOs[0] <> 0) or (FHeightPBOs[1] <> 0) then
          glDeleteBuffers(2, @FHeightPBOs[0]);
        if (FSurfPBOs[0] <> 0) or (FSurfPBOs[1] <> 0) then
          glDeleteBuffers(2, @FSurfPBOs[0]);
        if (FPBOs[0] <> 0) or (FPBOs[1] <> 0) then
          glDeleteBuffers(2, @FPBOs[0]);
        if FOutputTex <> 0 then
          glDeleteTextures(1, @FOutputTex);
        wglMakeCurrent(0, 0);
      end;
      wglDeleteContext(FGLContext);
    except
    end;
    FGLContext := 0;
  end;
  if (FDummyWnd <> 0) and (FDummyDC <> 0) then
    ReleaseDC(FDummyWnd, FDummyDC);
  if FDummyWnd <> 0 then
    DestroyWindow(FDummyWnd);
  FDummyWnd := 0;
  FDummyDC := 0;
  FGLInitialized := False;
end;


procedure TSkiaCatlingCommando3D.EnsureOutputTexture(W, H: Integer);
var
  NewSize: NativeInt;
  I: Integer;
begin
  if (FOutputTex <> 0) and (FTexWidth = W) and (FTexHeight = H) then
    Exit;
  if FOutputTex <> 0 then
    glDeleteTextures(1, @FOutputTex);
  FTexWidth := W;
  FTexHeight := H;
  SetLength(FPixelBuffer, W * H * 4);
  FillChar(Pointer(FPixelBuffer)^, Length(FPixelBuffer), 0);
  glGenTextures(1, @FOutputTex);
  glBindTexture(GL_TEXTURE_2D, FOutputTex);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, W, H);
  glBindTexture(GL_TEXTURE_2D, 0);

  // (Re)create the two PBOs used for the async glGetTexImage readback.
  // The first frame shows the zeroed CPU
  // buffer while the first PBO transfer is still in flight.
  for I := 0 to 1 do
    if FPBOs[I] <> 0 then
      glDeleteBuffers(1, @FPBOs[I]);
  FPBOs[0] := 0;
  FPBOs[1] := 0;
  glGenBuffers(2, @FPBOs[0]);
  NewSize := NativeInt(W) * NativeInt(H) * 4;
  FPBOSize := NewSize;
  for I := 0 to 1 do
  begin
    glBindBuffer(GL_PIXEL_PACK_BUFFER, FPBOs[I]);
    glBufferData(GL_PIXEL_PACK_BUFFER, NewSize, nil, GL_STREAM_READ);
  end;
  glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
  FPBOIndex := 0;
  FPBOHasData := False;
end;

{ =============================================================================
  COMMAND LIST (worker thread only)
  Commands are 8 uints each - see SRC_COMMANDS for the encoding. The list is
  rebuilt every frame from the pending actions + the current brush stroke.
============================================================================= }

procedure TSkiaCatlingCommando3D.AddCmd(const Fields: array of Cardinal);
var
  I: Integer;
begin
  if FCmdCount >= MAX_COMMANDS then
    Exit;
  for I := 0 to High(Fields) do
    FCmdData[FCmdCount * CMD_FIELD_COUNT + I] := Fields[I];
  Inc(FCmdCount);
end;

procedure TSkiaCatlingCommando3D.AddClearCmd;
begin
  AddCmd([CMD_CLEAR, 0, 0, 0, 0, 0, 0, 0]);
end;

procedure TSkiaCatlingCommando3D.AddSphereCmd(AX, AY, AZ, ARadius: Integer; AMat: TMaterialType; AScatter: Boolean);
var
  Flags: Cardinal;
begin
  if AScatter then
    Flags := 1
  else
    Flags := 0;
  AddCmd([CMD_SPHERE, Cardinal(AX), Cardinal(AY), Cardinal(AZ),
    Cardinal(Round(ARadius * 4)), Flags, 0, Cardinal(Ord(AMat))]);
end;

procedure TSkiaCatlingCommando3D.AddBoxCmd(AX0, AX1, AY0, AY1, AZ0, AZ1: Integer; AMat: TMaterialType);
begin
  AddCmd([CMD_BOX, Cardinal(AX0), Cardinal(AX1), Cardinal(AY0), Cardinal(AY1),
    Cardinal(AZ0), Cardinal(AZ1), Cardinal(Ord(AMat))]);
end;

procedure TSkiaCatlingCommando3D.AddShellCmd(ACX, ACZ, AY0, AY1: Integer; AOuter, AInner: Single; AMat: TMaterialType);
begin
  AddCmd([CMD_SHELL, Cardinal(ACX), Cardinal(ACZ), Cardinal(AY0), Cardinal(AY1),
    Cardinal(Round(AOuter * 4)), Cardinal(Round(AInner * 4)), Cardinal(Ord(AMat))]);
end;

procedure TSkiaCatlingCommando3D.BuildPresetCommands(APreset: Integer);
type
  { Local exclusion / water rectangle of the terrain scatter (hills + trees) -
    build-time only, no game state. }
  TSbxArea = record
    X0, X1, Z0, Z1: Integer;
  end;
var
  I: Integer;
  FX, FZ, FR: Single;
  BaseH, PBX, B1, B2: Integer;
  Side, MX, MY, MZ, SX0, SX1: Integer;
  Seed, Variant, CorridorZ, CorridorW, FZ1, FZ2, Fd1, Fd2: Integer;
  { Target water level of the arena, derived from the chosen map height -
    see the computation below. }
  WaterLevel: Integer;
  { Seeded hills + trees, exclusion zones and water rectangles for the
    placement search, plus lake centre / radii of terrain variant 3. }
  Areas: array of TSbxArea;
  Water: array of TSbxArea;
  HillCnt, HillX, HillZ, HillH, HillR, Layer, Attempt, ModK: Integer;
  LakeX, LakeZ, LakeR, LakeRx, LakeRz: Integer;
  TreeTarget, TreesDone, TreeN, TrunkH, Half, CrownX, CrownZ, OffX, OffZ: Integer;
  TX, TZ: Integer;
  FailTries: Integer;
  HasWater, Dry: Boolean;
  TreeXs, TreeZs: array[0..35] of Integer;   // up to 34 trees + slack

  { Adds an exclusion rectangle (bases / modules / corridor / fords and -
    later - the hill footprints, so trees never grow on a dune side). }
  procedure AddArea(X0, X1, Z0, Z1: Integer);
  var
    N: Integer;
  begin
    N := Length(Areas);
    SetLength(Areas, N + 1);
    Areas[N].X0 := X0;
    Areas[N].X1 := X1;
    Areas[N].Z0 := Z0;
    Areas[N].Z1 := Z1;
  end;

  { True when (X, Z) lies inside any exclusion rectangle (with Margin). }
  function InArea(X, Z, Margin: Integer): Boolean;
  var
    K: Integer;
  begin
    Result := False;
    for K := 0 to High(Areas) do
      if (X >= Areas[K].X0 - Margin) and (X <= Areas[K].X1 + Margin)
        and (Z >= Areas[K].Z0 - Margin) and (Z <= Areas[K].Z1 + Margin) then
        Exit(True);
  end;

  { Adds a water rectangle (dry ground / oasis placement of the trees). }
  procedure AddWater(X0, X1, Z0, Z1: Integer);
  var
    N: Integer;
  begin
    N := Length(Water);
    SetLength(Water, N + 1);
    Water[N].X0 := X0;
    Water[N].X1 := X1;
    Water[N].Z0 := Z0;
    Water[N].Z1 := Z1;
  end;

  { True when (X, Z) lies inside a water rectangle (with Margin) - such
    columns are NOT dry ground, trees must not stand in them. }
  function InWater(X, Z, Margin: Integer): Boolean;
  var
    K: Integer;
  begin
    Result := False;
    for K := 0 to High(Water) do
      if (X >= Water[K].X0 - Margin) and (X <= Water[K].X1 + Margin)
        and (Z >= Water[K].Z0 - Margin) and (Z <= Water[K].Z1 + Margin) then
        Exit(True);
  end;

  { Euclidean distance of (X, Z) to the nearest water rectangle border
    (0 inside) - the trees PREFER the oasis band near the water. }
  function WaterDist(X, Z: Integer): Single;
  var
    K: Integer;
    DX, DZ: Single;
  begin
    Result := 9000.0;
    for K := 0 to High(Water) do
    begin
      DX := Max(Water[K].X0 - X, X - Water[K].X1);
      if DX < 0 then
        DX := 0;
      DZ := Max(Water[K].Z0 - Z, Z - Water[K].Z1);
      if DZ < 0 then
        DZ := 0;
      if (DX = 0) and (DZ = 0) then
        Exit(0.0);
      if Hypot(DX, DZ) < Result then
        Result := Hypot(DX, DZ);
    end;
  end;

  { True when another tree already stands within 3 voxels of (X, Z). }
  function TreeTooClose(X, Z: Integer): Boolean;
  var
    K: Integer;
  begin
    Result := False;
    for K := 0 to TreeN - 1 do
      if (Abs(TreeXs[K] - X) <= 3) and (Abs(TreeZs[K] - Z) <= 3) then
        Exit(True);
  end;

begin
  AddClearCmd;
  // The arena was authored for 96x96 ground area; it is stretched onto the
  // active world size so it works on every grid (Y stays absolute).
  // The BASES are plain open sand-castle ring walls around the base centre
  // columns; the destructible module cores (mortar / ramp / pad gates) are
  // built separately at the positions the game layer computes.
  FX := FGridX / 96.0;
  FZ := FGridZ / 96.0;
  FR := (FX + FZ) * 0.5;
  if APreset = 1 then
  begin
    // ---- Battle arena: player left, AI right, RANDOM terrain variant ----
    // Flat ground line: Y = 18..22 at GridY = 48, Y = 24..28 at GridY = 64
    // (thin sand floor, the upper half of the box stays free for combat).
    if FGridY <= 48 then
      BaseH := ARENA_BASE_LOW
    else if FGridY <= 64 then
      BaseH := ARENA_BASE_LOW64
    else
      BaseH := ARENA_BASE_HIGH64;
    // Tell the game layer the ground line its castle core modules sit on
    // (ModuleCore is the single source of truth for both sides).
    FGame.SetArenaGround(BaseH);
    { The TARGET WATER LEVEL is coupled to the chosen map height:
      WaterLevel = BaseH - 2, clamped to a sane band. With the relative
      level the trenches and water basins fill up to two voxels below the
      flat arena floor on Y = 48, Y = 64 and every other World-Size alike
      (the guaranteed corridor + fords stay dry - they are painted AFTER
      the water, see below). }
    WaterLevel := EnsureRange(BaseH - 2, 4, FGridY - 8);
    // Terrain variant comes from the arena seed: 0 = open dunes,
    // 1 = river with dry land bridge, 2 = part trench with fords,
    // 3 = a single round / oval lake. Bases and the guaranteed
    // tank corridor are NOT part of the variant terrain - they keep
    // their flat sand floor at BaseH on every variant.
    Seed := FArenaSeed;
    if Seed < 0 then
      Seed := ArenaRandom(4);
    Variant := Seed mod 4;
    // Solid sand ground plate: the flat arena floor - the ONLY plate there
    // is; both bases sit directly on top of it (see the ring walls below).
    AddBoxCmd(0, FGridX - 1, 0, BaseH, 0, FGridZ - 1, TMaterialType.mtSand);
    PBX := Max(6, FGridX div 12);
    // ---- OPEN SAND CASTLES (no floor plates, no floating roofs) ----------
    // Base centre column (player left / AI right); every base is ONLY an
    // earthed, open-topped ring wall of MAT_SAND:
    //   - height BaseH + 1 .. BaseH + 3 (3 sand voxels above the flat floor)
    //   - NO stone sockets, NO mtArmorP/mtArmorE marker strips at BaseH + 2,
    //     NO full mtWood roof plate at BaseH + 4, NO stone ground plates -
    //     the flat arena sand floor (BaseH) IS the base ground.
    //   - a WIDE exit opening faces the battlefield centre so every unit
    //     standing on the flat floor can drive out freely at once.
    // All units spawn directly on the flat sand floor (BaseH) - nothing
    // elevated, nothing to ramp down from, nothing floating above them.
    for Side := 0 to 1 do
    begin
      // outer ring wall footprint (sand, open top - no lid of any kind)
      if Side = 0 then
        AddBoxCmd(Max(1, PBX - 4), PBX + 4, BaseH + 1, BaseH + 3,
          (FGridZ div 2) - 5, (FGridZ div 2) + 5, TMaterialType.mtSand)
      else
        AddBoxCmd(FGridX - 1 - PBX - 4, FGridX - 1 - PBX + 4, BaseH + 1, BaseH + 3,
          (FGridZ div 2) - 5, (FGridZ div 2) + 5, TMaterialType.mtSand);
      // hollow the interior down to the flat floor: the inside of the ring
      // stays clear air above BaseH, units stand directly on the sand floor
      if Side = 0 then
        AddBoxCmd(Max(1, PBX - 3), PBX + 3, BaseH + 1, BaseH + 3,
          (FGridZ div 2) - 4, (FGridZ div 2) + 4, TMaterialType.mtEmpty)
      else
        AddBoxCmd(FGridX - 1 - PBX - 3, FGridX - 1 - PBX + 3, BaseH + 1, BaseH + 3,
          (FGridZ div 2) - 4, (FGridZ div 2) + 4, TMaterialType.mtEmpty);
      // WIDE EXIT towards the battlefield centre: carve the full wall height
      // (BaseH + 1 .. BaseH + 3) out of the ring-facing side across 9 voxels
      // of Z around the base centre - tanks and catlings leave instantly.
      if Side = 0 then
        AddBoxCmd(PBX + 3, PBX + 4, BaseH + 1, BaseH + 3,
          (FGridZ div 2) - 4, (FGridZ div 2) + 4, TMaterialType.mtEmpty)
      else
        AddBoxCmd(FGridX - 1 - PBX - 4, FGridX - 1 - PBX - 3, BaseH + 1, BaseH + 3,
          (FGridZ div 2) - 4, (FGridZ div 2) + 4, TMaterialType.mtEmpty);
      // ---- Castle core modules (both halves) ------------------------------
      // The FUNCTION GATES of the game layer (mortar fire / tank spawns /
      // heli radar) stand OUTSIDE the base rings along Z (D/6, D/3, 5D/6) -
      // they are small pure-sand shapes (plus a single wood beacon voxel),
      // NOT base floor plates or floating roofs: everything stands earthed
      // on the flat sand floor and is fully destructible.
      // The mortar gate is the ROCKET SILO - exactly ONE
      // destructible mtWall ANCHOR VOXEL directly on the flat floor at
      // (SiloX, BaseH + 1, SiloZ). The single wall voxel holds against the
      // powder physics while every blast / shovel can still destroy it.
      // The VISIBLE silo
      // look (flat ring, open hatch, subtle team glow rim) is a pure render
      // SDF over this position (evalSiloSDF, uploaded while intact), and
      // the mortar shells launch fixed at (SiloX, BaseH + 5.0, SiloZ) -
      // see TSandboxGame.FireMortar / SiloIntact.
      // Tank ramp: stepped sand staircase - core = top step.
      // Heli pad: flat sand pad with a wood beacon - core = beacon top.
      if FGame.SiloPos(Side, MX, MY, MZ) then
        // exactly ONE anchor voxel - the whole silo gameplay-wise
        AddBoxCmd(MX, MX, BaseH + 1, BaseH + 1, MZ, MZ,
          TMaterialType.mtWall);
      if FGame.ModuleCore(Side, smkRamp, MX, MY, MZ) then
        for I := 0 to 2 do
        begin
          if Side = 0 then
          begin
            SX0 := MX - 1 - 2 * (2 - I);
            SX1 := SX0 + 2;
          end
          else
          begin
            SX1 := MX + 1 + 2 * (2 - I);
            SX0 := SX1 - 2;
          end;
          AddBoxCmd(SX0, SX1, BaseH + 1, BaseH + 1 + I, MZ - 2, MZ + 2,
            TMaterialType.mtSand);
        end;
      if FGame.ModuleCore(Side, smkPad, MX, MY, MZ) then
      begin
        AddBoxCmd(MX - 2, MX + 2, BaseH + 1, BaseH + 1, MZ - 2, MZ + 2,
          TMaterialType.mtSand);
        AddBoxCmd(MX, MX, BaseH + 2, MY, MZ, MZ, TMaterialType.mtWood);
      end;
    end;
    // Guaranteed tank corridor: an >= 8 voxel wide, slope <= 1 lane straight
    // from the left to the right base along a seeded Z line. Every terrain
    // variant is carved so this lane stays perfectly flat sand.
    CorridorZ := FGridZ div 2 + ((Seed * 37) mod 17) - 8;
    if CorridorZ < 8 then
      CorridorZ := 8;
    if CorridorZ > FGridZ - 9 then
      CorridorZ := FGridZ - 9;
    CorridorW := 4; // half width -> lane >= 8 voxels across
    { ---- Exclusion zones for the terrain scatter ----
      Both base rings, both silos / ramps / pads and the guaranteed tank
      corridor band are fully excluded from the hill / tree / lake
      placement. The setup runs BEFORE the variant terrain so the LAKE
      search of variant 3 can use the same zones; the variant branches
      below only ever APPEND (ford lane, water rectangles). The base rects
      are +/-13: the relaxed hill margin of only 2 still guarantees that
      even the largest dune shoulder (radius 12 - margin 2 = 10 voxels
      penetration) never touches the hollow base interior (+/-3/+/-4) -
      the bases stay flat on BaseH. }
    AddArea(Max(1, PBX - 13), PBX + 13, (FGridZ div 2) - 13, (FGridZ div 2) + 13);
    AddArea(FGridX - 1 - PBX - 13, Min(FGridX - 2, FGridX - 1 - PBX + 13),
      (FGridZ div 2) - 13, (FGridZ div 2) + 13);
    for Side := 0 to 1 do
      for ModK := 0 to 2 do
        if FGame.ModulePos(Side, TSbxModuleKind(ModK), MX, MZ) then
          AddArea(MX - 10, MX + 10, MZ - 10, MZ + 10);
    AddArea(1, FGridX - 2, Max(1, CorridorZ - CorridorW - 4),
      Min(FGridZ - 2, CorridorZ + CorridorW + 4));

    // ---- Variant terrain ------------------------------------------------
    case Variant of
      0:
      begin
        // Open sand plane with flat dunes + single rock/sand covers:
        // shallow dunes never exceed 2 voxels so SBX_MAX_STEP = 3 holds.
        for I := 0 to 3 do
          AddSphereCmd((FGridX div 5) * (I + 1) - FGridX div 10, BaseH + 2,
            (FGridZ div 4) * ((I * 3) mod 4 + 1) div 4 + FGridZ div 8,
            Max(4, FGridX div 20), TMaterialType.mtSand, False);
      end;
      1:
      begin
        // Split river course (two basins) with a WIDE dry land bridge:
        // water pools in Z-bands left/right of the corridor, the corridor
        // band itself stays dry sand so tanks cross easily.
        // fill up to the dynamic WaterLevel (BaseH - 2)
        // - the river reaches two
        // voxels below the flat floor on EVERY map height.
        FZ1 := Max(4, CorridorZ - CorridorW - Max(10, FGridZ div 5));
        FZ2 := Min(FGridZ - 5, CorridorZ + CorridorW + Max(10, FGridZ div 5));
        AddBoxCmd(FGridX div 3, (2 * FGridX) div 3, 0, WaterLevel, 2, FZ1, TMaterialType.mtWater);
        AddBoxCmd(FGridX div 3, (2 * FGridX) div 3, 0, WaterLevel, FZ2, FGridZ - 3, TMaterialType.mtWater);
        { Remember the water rectangles for the tree placement - dry ground NEAR
          these bands is the oasis zone. }
        AddWater(FGridX div 3, (2 * FGridX) div 3, 2, FZ1);
        AddWater(FGridX div 3, (2 * FGridX) div 3, FZ2, FGridZ - 3);
      end;
      3:
      begin
        { Variant 3: a SINGLE round / oval lake - one flattened disc of water
          filled up to WaterLevel (like the river basins), placed
          deterministically via the arena seed AWAY from both bases and the
          guaranteed tank corridor (the exclusion zones are set up above the
          variant block for exactly this search). The shape is a rounded
          rectangle - a wide plus a long water box, i.e. the full rectangle
          minus the four outermost corners, the same octagon trick the big
          tree crowns use. }
        LakeR := 5 + ((Seed shr 5) mod 4);   // 5..8 voxels long radius
        LakeX := -1;
        LakeZ := -1;
        for Attempt := 0 to 15 do
        begin
          LakeX := LakeR + 4 + ArenaRandom(Max(1, FGridX - 2 * LakeR - 8));
          LakeZ := LakeR + 4 + ArenaRandom(Max(1, FGridZ - 2 * LakeR - 8));
          if not InArea(LakeX, LakeZ, LakeR + 4) then
            Break;   // free spot found - bases / modules / corridor stay dry
          LakeX := -1;
        end;
        if LakeX >= 0 then
        begin
          LakeRx := LakeR;                     // long radius (X)
          LakeRz := Max(2, (LakeR * 2) div 3); // oval: shorter radius (Z)
          // rounded rectangle: wide + long water box = rectangle minus
          // the outermost 1x1 corners (fills up to WaterLevel)
          AddBoxCmd(LakeX - LakeRx, LakeX + LakeRx, 0, WaterLevel,
            LakeZ - (LakeRz - 1), LakeZ + (LakeRz - 1), TMaterialType.mtWater);
          AddBoxCmd(LakeX - (LakeRx - 1), LakeX + (LakeRx - 1), 0, WaterLevel,
            LakeZ - LakeRz, LakeZ + LakeRz, TMaterialType.mtWater);
          { The lake counts as WATER for the tree placement (dry ground beside it
            = the oasis band) and as an exclusion zone for the hills so no
            dune grows into the basin. }
          AddWater(LakeX - LakeRx, LakeX + LakeRx, LakeZ - LakeRz, LakeZ + LakeRz);
          AddArea(LakeX - LakeRx - 2, LakeX + LakeRx + 2,
            LakeZ - LakeRz - 2, LakeZ + LakeRz + 2);
        end;
      end;
    else
      begin
        // Part trench (shortened central trench) with 1..2 random sand
        // fords / wood bridges carved across it.
        B1 := CorridorZ; // ford lane = the guaranteed corridor line
        B2 := (FGridZ div 2) + ((Seed * 53) mod Max(1, FGridZ div 2));
        if Abs(B2 - B1) < 8 then
          B2 := B1 + 8 * (1 - 2 * (Seed mod 2));
        B2 := Max(4, Min(FGridZ - 5, B2));
        // carve the trench between the two fords only (part trench)
        Fd1 := Min(B1, B2);
        Fd2 := Max(B1, B2);
        if Fd1 > 4 then
          AddBoxCmd((FGridX div 2) - 2, (FGridX div 2) + 1, 0, BaseH, 4, Fd1 - 4, TMaterialType.mtEmpty);
        if Fd2 < FGridZ - 5 then
          AddBoxCmd((FGridX div 2) - 2, (FGridX div 2) + 1, 0, BaseH, Fd2 + 4, FGridZ - 1, TMaterialType.mtEmpty);
        AddBoxCmd((FGridX div 2) - 2, (FGridX div 2) + 1, 0, BaseH, Fd1 + 4, Fd2 - 4, TMaterialType.mtEmpty);
        // water only at the carved bottom, NOT inside the ford lanes -
        // filled up to the dynamic WaterLevel (BaseH - 2)
        // so the carved trench sections
        // become equally deep water canals on every map height
        if Fd1 > 4 then
          AddBoxCmd((FGridX div 2) - 2, (FGridX div 2) + 1, 0, WaterLevel, 4, Fd1 - 4, TMaterialType.mtWater);
        if Fd2 < FGridZ - 5 then
          AddBoxCmd((FGridX div 2) - 2, (FGridX div 2) + 1, 0, WaterLevel, Fd2 + 4, FGridZ - 1, TMaterialType.mtWater);
        { Remember the water-filled trench sections AND the dry carved middle
          section for the tree placement (a trunk over a carved trench would
          float), and keep the second ford lane free of hills + trees so the
          crossing stays guaranteed. }
        if Fd1 > 4 then
          AddWater((FGridX div 2) - 2, (FGridX div 2) + 1, 4, Fd1 - 4);
        if Fd2 < FGridZ - 5 then
          AddWater((FGridX div 2) - 2, (FGridX div 2) + 1, Fd2 + 4, FGridZ - 1);
        if Fd2 - 4 > Fd1 + 4 then
          AddWater((FGridX div 2) - 2, (FGridX div 2) + 1, Fd1 + 4, Fd2 - 4);
        AddArea((FGridX div 2) - 8, (FGridX div 2) + 7, B2 - 6, B2 + 6);
        { The SECOND ford is a GROUND-LEVEL SAND FORD - a solid MAT_SAND fill
          from Y = 0 (trench bottom) up to BaseH across the ford lane. The
          sand ford is earthed all the way down, fully destructible and
          blends into the guaranteed corridor sand. }
        AddBoxCmd((FGridX div 2) - 2, (FGridX div 2) + 1, 0, BaseH,
          Max(1, B2 - 2), Min(FGridZ - 2, B2 + 2), TMaterialType.mtSand);
      end;
    end;

    { ---- THE guaranteed corridor (flat sand, slope 0, width >= 8, from
      left edge to right edge). It is painted BEFORE the hills / trees on
      purpose: applyPaint can never remove a solid, so a late flatten
      could not clear anything anyway - the lane stays guaranteed through
      the PLACEMENT EXCLUSIONS above (no hill shoulder, no trunk, no
      crown reaches into the band), and this command only restores the
      floor where the variant carved it. }
    AddBoxCmd(1, FGridX - 2, 0, BaseH, Max(1, CorridorZ - CorridorW),
      Min(FGridZ - 2, CorridorZ + CorridorW), TMaterialType.mtSand);

    { =====================================================================
      GENTLE SEEDED HILLS - soft sand dunes and flat ridges of +3..+9
      voxels above the flat floor, deterministically placed via the arena
      seed, AWAY from both bases / module cores and the guaranteed tank
      corridor. Every hill is a stack of concentric 1-voxel-tall sand boxes
      shrinking by 1 voxel per layer, so the slope never exceeds 1 voxel
      per step and tanks simply drive over them. 3..5 hills with a RELAXED
      distance check of only InArea(.., 2). The widened base rects (+/-13)
      keep the hollow base interiors flat, and the <= 1:1 slope keeps even
      a dune shoulder that reaches the corridor edge fully drivable.
      ===================================================================== }
    HillCnt := 3 + ((Seed shr 4) mod 3);          // 3..5 hills
    for I := 1 to HillCnt do
    begin
      if FCmdCount >= MAX_COMMANDS - 12 then
        Break;   // keep command budget for the trees + safety margin
      HillH := 3 + ((Seed shr (6 + I)) mod 7);   // +3..+9 voxels tall
      HillR := HillH + 1 + ((Seed shr (9 + I)) mod 3); // flat shoulder
      // deterministic search for a free centre: the RELAXED margin of 2
      // accepts far more spots - only the zone rects themselves plus 2
      // voxels are off limits for the CENTRE
      MX := -1;
      MZ := -1;
      for Attempt := 0 to 11 do
      begin
        HillX := HillR + 2 + ArenaRandom(Max(1, FGridX - 2 * HillR - 4));
        HillZ := HillR + 2 + ArenaRandom(Max(1, FGridZ - 2 * HillR - 4));
        if not InArea(HillX, HillZ, 2) then
        begin
          MX := HillX;
          MZ := HillZ;
          Break;
        end;
      end;
      if MX < 0 then
        Continue;   // no free spot for this hill - try the next one
      // stacked concentric 1-voxel layers: layer L covers radius
      // (HillR - L), so every step sideways drops at most 1 voxel
      for Layer := 0 to HillH - 1 do
        AddBoxCmd(MX - (HillR - Layer), MX + (HillR - Layer),
          BaseH + 1 + Layer, BaseH + 1 + Layer,
          MZ - (HillR - Layer), MZ + (HillR - Layer), TMaterialType.mtSand);
      // hill footprint becomes an exclusion zone for the trees (a trunk
      // starting at BaseH + 1 would stand IN the dune, half buried)
      AddArea(MX - HillR - 1, MX + HillR + 1, MZ - HillR - 1, MZ + HillR + 1);
    end;

    { =====================================================================
      DETERMINISTIC TREES + SMALL OASIS GROUPS - 18..34 trees
      (HARD-CAPPED and additionally clamped against the MAX_COMMANDS - 4
      budget so even 1024+ worlds build in a blink: the COMMANDS pass
      evaluates every command for every voxel once per rebuild), scattered
      on DRY ground (GroundY > WaterLevel - outside every water rectangle),
      preferring the band NEAR the water (oasis groups), with >= 12 voxels
      distance to both bases and the rocket silos and outside the free
      8-voxel tank corridor. The trees are compact: a 1x1 mtWood trunk of
      2..4 voxels (rarely 5), palms lean 1 voxel sideways from half the
      height up, and the crowns are mostly flat 3x1x3 or two-layer 3x2x3
      mtPlant caps; only ~20 % grow the big 5x2x5 crown without the
      outermost corners (= a 5x3 + 3x5 cross). The crowns are REAL voxels,
      so uMaxActiveY of the ray clip includes them automatically via the
      heightmap.
      ===================================================================== }
    TreeTarget := 18 + ((Seed shr 11) mod 17);   // 18..34 (seeded)
    if TreeTarget > 34 then
      TreeTarget := 34;                           // HARD CAP
    TreesDone := 0;
    TreeN := 0;
    HasWater := Length(Water) > 0;
    FailTries := 0;
    while (TreesDone < TreeTarget) and (FailTries < 60) do
    begin
      if FCmdCount >= MAX_COMMANDS - 4 then
        Break;   // never eat the command budget (AddCmd drops silently)
      // deterministic spot search: prefer dry ground near the water for
      // the first candidates of every group (the oasis band), fall back
      // to any dry spot, cancel after too many failures
      TX := -1;
      TZ := -1;
      Dry := False;
      for Attempt := 0 to 19 do
      begin
        TX := 4 + ArenaRandom(Max(1, FGridX - 8));
        TZ := 4 + ArenaRandom(Max(1, FGridZ - 8));
        if InArea(TX, TZ, 2) or TreeTooClose(TX, TZ) or InWater(TX, TZ, 1) then
          Continue;
        Dry := True;   // outside every water rectangle = dry ground
        if HasWater and (Attempt < 10) and (WaterDist(TX, TZ) > 14.0) then
          Continue;   // first tries prefer the near-water oasis band
        Break;
      end;
      if (not Dry) or (TX < 0) then
      begin
        Inc(FailTries);
        Continue;
      end;
      FailTries := 0;
      // ---- build the tree (2..4 box commands) --------------------------
      // compact trunk of 2..4 voxels, rarely a taller one (5)
      TrunkH := 2 + ArenaRandom(3);
      if ArenaRandom(9) = 0 then
        TrunkH := 5;
      CrownX := TX;
      CrownZ := TZ;
      if (ArenaRandom(10) < 4) and (TrunkH >= 4) then
      begin
        // PALM: the lower half stands straight, the upper half leans
        // exactly 1 voxel sideways (alternating X / Z via the seed)
        Half := TrunkH div 2;
        if ArenaRandom(2) = 0 then
        begin
          OffX := 1 - 2 * ArenaRandom(2);   // +1 or -1
          OffZ := 0;
          AddBoxCmd(TX, TX, BaseH + 1, BaseH + Half, TZ, TZ, TMaterialType.mtWood);
          AddBoxCmd(TX + OffX, TX + OffX, BaseH + Half + 1, BaseH + TrunkH,
            TZ, TZ, TMaterialType.mtWood);
          CrownX := TX + OffX;
        end
        else
        begin
          OffX := 0;
          OffZ := 1 - 2 * ArenaRandom(2);
          AddBoxCmd(TX, TX, BaseH + 1, BaseH + Half, TZ, TZ, TMaterialType.mtWood);
          AddBoxCmd(TX, TX, BaseH + Half + 1, BaseH + TrunkH,
            TZ + OffZ, TZ + OffZ, TMaterialType.mtWood);
          CrownZ := TZ + OffZ;
        end;
      end
      else
        // straight trunk: one 1x1 column of mtWood
        AddBoxCmd(TX, TX, BaseH + 1, BaseH + TrunkH, TZ, TZ,
          TMaterialType.mtWood);
      // crown on the trunk top: mostly COMPACT caps (flat 3x1x3
      // or two-layer 3x2x3), only ~20 % the big 5x2x5 crown
      MY := BaseH + 1 + TrunkH;
      if ArenaRandom(5) = 0 then
      begin
        // big crown (~20 %): 5x2x5 WITHOUT the outermost corners
        // (= 5x3 plus 3x5 cross = 21 of 25 columns)
        AddBoxCmd(CrownX - 2, CrownX + 2, MY, MY + 1, CrownZ - 1, CrownZ + 1,
          TMaterialType.mtPlant);
        AddBoxCmd(CrownX - 1, CrownX + 1, MY, MY + 1, CrownZ - 2, CrownZ + 2,
          TMaterialType.mtPlant);
      end
      else if ArenaRandom(2) = 0 then
        // compact two-layer crown: 3x2x3 of mtPlant
        AddBoxCmd(CrownX - 1, CrownX + 1, MY, MY + 1, CrownZ - 1, CrownZ + 1,
          TMaterialType.mtPlant)
      else
        // compact flat crown: 3x1x3 of mtPlant
        AddBoxCmd(CrownX - 1, CrownX + 1, MY, MY, CrownZ - 1, CrownZ + 1,
          TMaterialType.mtPlant);
      TreeXs[TreeN] := TX;
      TreeZs[TreeN] := TZ;
      Inc(TreeN);
      Inc(TreesDone);
    end;
  end;
end;

procedure TSkiaCatlingCommando3D.BuildCommands;
var
  CX, CY, CZ: Integer;
  Painting, Scatter: Boolean;
  Mat: TMaterialType;
  BR, GL: Integer;
begin
  FCmdCount := 0;
  FParamLock.Acquire;
  try
    if FPendingClear then
    begin
      AddClearCmd;
      FPendingClear := False;
    end;
    if FPendingPreset > 0 then
    begin
      BuildPresetCommands(FPendingPreset);
      FPendingPreset := 0;
    end;
    Mat := FSelectedMaterial;
    BR := FBrushRadius;
    GL := FGroundLevel;
    // Painting requires a held left button + the cursor inside the viewport
    Painting := (FPainting and (not FOverUI) and (FPickMode > 0));
  finally
    FParamLock.Release;
  end;
  if Painting and ComputePaintCenter(Mat, GL, CX, CY, CZ) then
  begin
    // Dynamic materials spray with the scattered airbrush flag, solids and
    // the eraser paint continuously (2D behaviour).
    case Mat of
      TMaterialType.mtSand, TMaterialType.mtSalt, TMaterialType.mtPowder,
      TMaterialType.mtWater, TMaterialType.mtOil, TMaterialType.mtLava,
      TMaterialType.mtAcid, TMaterialType.mtNitro, TMaterialType.mtFire,
      TMaterialType.mtSteam:
        Scatter := True;
    else
      Scatter := False;
    end;
    AddSphereCmd(CX, CY, CZ, BR, Mat, Scatter);
  end;
end;

{ =============================================================================
  MOUSE PICK + ORBIT CAMERA
============================================================================= }

procedure TSkiaCatlingCommando3D.UpdatePickFromData;
var
  Idx, Mode: Integer;
begin
  FPickMode := 0;
  Mode := Trunc(FPickData[0]);
  if Mode = 1 then
  begin
    // Exact 3D-DDA voxel hit (written by the RENDER pass)
    Idx := Trunc(FPickData[1]);
    if (Idx >= 0) and (Idx < FGridX * FGridY * FGridZ) then
    begin
      FPickX := Idx mod FGridX;
      FPickY := (Idx div FGridX) mod FGridY;
      FPickZ := Idx div (FGridX * FGridY);
      FPickNX := FPickData[5];
      FPickNY := FPickData[6];
      FPickNZ := FPickData[7];
      FPickMode := 1;
    end;
  end
  else if Mode = 2 then
  begin
    // Ground plane fallback (empty box): world hit -> grid column
    FPickGX := ClampI(Trunc((FPickData[2] - FBoxMinX) / VOXEL_WORLD), 0, FGridX - 1);
    FPickGZ := ClampI(Trunc((FPickData[4] - FBoxMinZ) / VOXEL_WORLD), 0, FGridZ - 1);
    FPickMode := 2;
  end;
  // publish the fresh pick for the MAIN thread - the dig
  // tool captures the start point of a click / drag on MouseDown, which
  // runs there (the pick itself stays worker-owned).
  FParamLock.Acquire;
  try
    FSharedPickMode := FPickMode;
    FSharedPickX := FPickX;
    FSharedPickY := FPickY;
    FSharedPickZ := FPickZ;
    FSharedPickGX := FPickGX;
    FSharedPickGZ := FPickGZ;
  finally
    FParamLock.Release;
  end;
end;

function TSkiaCatlingCommando3D.ComputePaintCenter(AMat: TMaterialType; ALevel: Integer; out CX, CY, CZ: Integer): Boolean;
begin
  Result := False;
  if FPickMode = 1 then
  begin
    if AMat = TMaterialType.mtEraser then
    begin
      // The eraser eats the surface itself, everything else is painted
      // one step in front of it (along the DDA face normal).
      CX := FPickX;
      CY := FPickY;
      CZ := FPickZ;
    end
    else
    begin
      CX := FPickX + Round(FPickNX);
      CY := FPickY + Round(FPickNY);
      CZ := FPickZ + Round(FPickNZ);
    end;
    Result := True;
  end
  else if FPickMode = 2 then
  begin
    CX := FPickGX;
    CY := ALevel;
    CZ := FPickGZ;
    Result := True;
  end;
  if Result then
  begin
    CX := ClampI(CX, 0, FGridX - 1);
    CY := ClampI(CY, 0, FGridY - 1);
    CZ := ClampI(CZ, 0, FGridZ - 1);
  end;
end;

procedure TSkiaCatlingCommando3D.ComputeCamera(out Eye, Fwd, Right, Up: TVec3);
const
  WORLD_UP: TVec3 = (X: 0.0; Y: 1.0; Z: 0.0);
var
  HorizR: Single;
begin
  // Spherical orbit around the pannable camera target (FTargetX/Y/Z)
  HorizR := FDist * Cos(FPitch);
  Eye.X := FTargetX + HorizR * Sin(FYaw);
  Eye.Y := FTargetY + FDist * Sin(FPitch);
  Eye.Z := FTargetZ + HorizR * Cos(FYaw);
  // eye -> target
  Fwd.X := FTargetX - Eye.X;
  Fwd.Y := FTargetY - Eye.Y;
  Fwd.Z := FTargetZ - Eye.Z;
  Fwd := VecNormalize(Fwd);
  Right := VecNormalize(VecCross(Fwd, WORLD_UP));
  Up := VecCross(Right, Fwd);
end;

{ =============================================================================
  GPU SIMULATION PIPELINE (worker thread, fixed 25 Hz tick)
  COMMANDS -> UNITS (one-shot stamp list) -> DETONATE -> PLAN -> PHYSICS
  (ping-pong) -> HEIGHTMAP -> OCCUPANCY -> height PBO readback queue.
  The RENDER pass runs every frame (free rate) in RenderFrame below, so the
  camera and the mouse pick stay smooth while the cell physics is fixed.
  Living units are drawn by their SDFs, the stamp list carries only the
  one-shot debris / payload records applied once per tick by RunUnitsPass.
============================================================================= }

procedure TSkiaCatlingCommando3D.RunSimulationTick(const ATime: Double);
var
  Mapped: Pointer;
  ZeroVal, ClaimNoneVal: Cardinal;
  HI: TSbxHeliInput;
  CI: TSbxControlInput;
  ClearCnt, WriteCnt: Integer;
  ArenaReset: Boolean;
begin
  wglMakeCurrent(FDummyDC, FGLContext);

  // ---- 1. Async readbacks (R8UI W*Z each, written one tick ago) ------------
  // Heightmap: topmost solid voxel per column. SurfaceMap: the material id
  // of that voxel (colours the minimap by the real terrain material).
  if FHeightHasData and (Length(FHeightMap) >= FGridX * FGridZ) then
  begin
    glBindBuffer(GL_PIXEL_PACK_BUFFER, FHeightPBOs[FHeightPBOIndex xor 1]);
    Mapped := glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, NativeInt(Int64(FGridX) * FGridZ), GL_MAP_READ_BIT);
    if Mapped <> nil then
    begin
      System.Move(Mapped^, FHeightMap[0], FGridX * FGridZ);
      glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
      FHeightValid := True;
      FMinimapDirty := True;
    end;
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
  end;
  if FSurfHasData and (Length(FSurfaceMap) >= FGridX * FGridZ) then
  begin
    glBindBuffer(GL_PIXEL_PACK_BUFFER, FSurfPBOs[FSurfPBOIndex xor 1]);
    Mapped := glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, NativeInt(Int64(FGridX) * FGridZ), GL_MAP_READ_BIT);
    if Mapped <> nil then
    begin
      System.Move(Mapped^, FSurfaceMap[0], FGridX * FGridZ);
      glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
      FMinimapDirty := True;
    end;
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
  end;

  // ---- 2. UI intents + game logic step (25 Hz) -----------------------------
  ApplyPendingGameActions;
  if FHeightValid then
    FGame.SetHeightmap(FHeightMap, True)
  else
    FGame.SetHeightmap(FHeightMap, False);
  { The surface material map feeds the bulk-matter classification (buried
    tanks + catling dig steps). It rides the same validity flag as the
    heightmap (both PBOs were queued together). }
  if FHeightValid then
    FGame.SetSurfaceMap(FSurfaceMap, True)
  else
    FGame.SetSurfaceMap(FSurfaceMap, False);
  { Unified direct control - the pending F/Control toggle is applied INSIDE
    the worker before the game step, then the held keys feed the
    TSbxControlInput of the taken-over unit (any kind). }
  if FPendingControlToggle then
  begin
    FPendingControlToggle := False;
    if FGame.ControlledUnitIdx >= 0 then
    begin
      FGame.ReleaseControl;      // F while controlling = hand back to RTS
      FControlledActive := False;
    end
    else if FGame.ControlSelectedUnit <> nil then
      FControlledActive := True; // F with a selection = take it over
  end;
  HI := HeliInputFromKeys;
  CI := ControlInputFromKeys;
  FGame.Update(TICK_INTERVAL, HI, CI);
  FParamLock.Acquire;
  try
    FControlledActive := (FGame.ControlledUnit <> nil);
  finally
    FParamLock.Release;
  end;
  // ---- 3. Command list (brush / presets + AI walls) ------------------------
  FParamLock.Acquire;
  try
    ArenaReset := (FPendingPreset = 1); // the arena preset id
  finally
    FParamLock.Release;
  end;
  if ArenaReset then
  begin
    // The Arena preset rebuilds the field. SetWorld MUST run BEFORE
    // BuildCommands: it resets the game layer (including FBaseH), and the
    // preset commands then report the real ground line back through
    // SetArenaGround. With the heli spawning at Y = FBaseH + 10 this
    // order guarantees the calm hover height is correct on every rebuild
    // (a stale FBaseH could spawn it inside terrain -> instant crash ->
    // respawn loop). A fresh battle then waits for the first heightmap of
    // the new terrain (two ticks).
    FGame.SetWorld(FGridX, FGridY, FGridZ);
    FHeightValid := False;
    FMinimapImage := nil;
    FMinimapDirty := True;
  end;
  BuildCommands;
  BuildGameCommands;
  if FCmdCount > 0 then
  begin
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, FCmdBuf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, NativeInt(MAX_COMMANDS * CMD_FIELD_COUNT * 4), @FCmdData[0], GL_DYNAMIC_COPY);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
  end;

  // ---- 4. CPU blasts + unit voxel stamps -----------------------------------
  UploadGameBuffers;
  ClearCnt := Integer(FStampData[0]);
  WriteCnt := Integer(FStampData[1]);

  // ---- 5. Clear the claim buffer + the blast queue being written -----------
  ClaimNoneVal := CLAIM_NONE_VALUE;
  ZeroVal := 0;
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, FClaimBuf);
  glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, @ClaimNoneVal);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, FBlastQueue[FBlastIndex xor 1]);
  glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, @ZeroVal);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

  // ---- 6. Bind all SSBOs (0 = current grid, 1 = next grid, ...) -------------
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, FVoxels[FGridIndex]);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, FVoxels[FGridIndex xor 1]);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, FPlanBuf);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, FClaimBuf);
  if FCmdCount > 0 then
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, FCmdBuf);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, FBlastQueue[FBlastIndex]);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, FBlastQueue[FBlastIndex xor 1]);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, FPickBuf);

  // ---- 7. COMMANDS pass (brush / clear / presets / AI walls) ----------------
  if FCmdCount > 0 then
  begin
    glUseProgram(FCmdProgram);
    glUniform1ui(FLocCmd_Frame, FFrame);
    glUniform1i(FLocCmd_Count, FCmdCount);
    glUniform3i(FLocCmd_Grid, FGridX, FGridY, FGridZ);
    glDispatchCompute(FWorkX, FWorkY, FWorkZ);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
  end;

  // ---- 8. UNITS pass (one-shot stamp list: team debris + wreck debris +
  // payload balls + debris clears - living units stamp nothing, they
  // are rendered by their procedural SDFs) ------------------------------
  // The list is uploaded exactly ONCE per tick by UploadGameBuffers.
  RunUnitsPass(ClearCnt, WriteCnt);

  // ---- 9. DETONATE pass (GPU chain queue + CPU-injected game blasts) -------
  glUseProgram(FDetonateProgram);
  glUniform1ui(FLocDet_Frame, FFrame);
  glUniform3i(FLocDet_Grid, FGridX, FGridY, FGridZ);
  glDispatchCompute(FWorkX, FWorkY, FWorkZ);
  glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

  // ---- 10. PLAN pass (movement intents + atomic claims) ---------------------
  glUseProgram(FPlanProgram);
  glUniform1ui(FLocPlan_Frame, FFrame);
  glUniform3i(FLocPlan_Grid, FGridX, FGridY, FGridZ);
  glDispatchCompute(FWorkX, FWorkY, FWorkZ);
  glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

  // ---- 11. PHYSICS pass (resolves claims into the NEXT grid) ----------------
  glUseProgram(FPhysProgram);
  glUniform1ui(FLocPhys_Frame, FFrame);
  glUniform3i(FLocPhys_Grid, FGridX, FGridY, FGridZ);
  glDispatchCompute(FWorkX, FWorkY, FWorkZ);
  glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

  // Ping-pong the voxel grids and the blast queues: the freshly written
  // buffers become "current" for the RENDER pass and the next tick.
  FGridIndex := FGridIndex xor 1;
  FBlastIndex := FBlastIndex xor 1;
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, FVoxels[FGridIndex]);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, FVoxels[FGridIndex xor 1]);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, FBlastQueue[FBlastIndex]);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, FBlastQueue[FBlastIndex xor 1]);

  // ---- 12. HEIGHTMAP pass (R8UI topmost solid voxel + surface material) ----
  glUseProgram(FHeightProgram);
  glUniform3i(FLocHeight_Grid, FGridX, FGridY, FGridZ);
  glBindImageTexture(2, FHeightTex, 0, 0, 0, GL_WRITE_ONLY, GL_R8UI);
  glBindImageTexture(3, FSurfaceTex, 0, 0, 0, GL_WRITE_ONLY, GL_R8UI);
  glDispatchCompute(FGridX div 8, FGridZ div 8, 1);
  glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

  // ---- 13. OCCUPANCY pass (coarse 8x8x8 blocks for the DDA skip) ------------
  glUseProgram(FOccProgram);
  glUniform3i(FLocOcc_Grid, FGridX, FGridY, FGridZ);
  glBindImageTexture(1, FOccTex, 0, 1, 0, GL_WRITE_ONLY, GL_R8UI);
  glDispatchCompute((FGridX div 8 + 3) div 4, (FGridY div 8 + 3) div 4, (FGridZ div 8 + 3) div 4);
  glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

  // ---- 14. Queue the heightmap + surface readbacks into PBOs (async) ---------
  glBindTexture(GL_TEXTURE_2D, FHeightTex);
  glBindBuffer(GL_PIXEL_PACK_BUFFER, FHeightPBOs[FHeightPBOIndex]);
  glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_BYTE, nil);
  glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
  glBindTexture(GL_TEXTURE_2D, 0);
  FHeightPBOIndex := FHeightPBOIndex xor 1;
  FHeightHasData := True;
  // surface material id of the same topmost voxel (minimap colours)
  glBindTexture(GL_TEXTURE_2D, FSurfaceTex);
  glBindBuffer(GL_PIXEL_PACK_BUFFER, FSurfPBOs[FSurfPBOIndex]);
  glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_BYTE, nil);
  glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
  glBindTexture(GL_TEXTURE_2D, 0);
  FSurfPBOIndex := FSurfPBOIndex xor 1;
  FSurfHasData := True;

  Inc(FFrame);
  glUseProgram(0);
end;

procedure TSkiaCatlingCommando3D.RenderFrame(const ATime: Double; ViewW, ViewH, SimW, SimH: Integer);
var
  Mapped: Pointer;
  WritePBO: Cardinal;
  Eye, Fwd, Right, UpV: TVec3;
  TanY, MX, MY: Single;
  PickX, PickY, PickActive, CursorVis: Integer;
  CX, CY, CZ: Integer;
  CurWX, CurWY, CurWZ, CurR: Single;
  TB: TPowderToolbar;
  BR, GL: Integer;
  MatC: TMaterialType;
  InfoRect: TRectF;
  SideLocal: Boolean;
  MM: TRectF;
begin
  wglMakeCurrent(FDummyDC, FGLContext);
  EnsureOutputTexture(SimW, SimH);

  // No world yet (the very first frame runs before the first tick has
  // applied the world preset): nothing to render from.
  if FOccTex = 0 then
    Exit;

  // ---- Async readback of the PREVIOUS frame's image PBO --------------------
  if FPBOHasData then
  begin
    glBindBuffer(GL_PIXEL_PACK_BUFFER, FPBOs[FPBOIndex xor 1]);
    Mapped := glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, FPBOSize, GL_MAP_READ_BIT);
    if Mapped <> nil then
    begin
      System.Move(Mapped^, Pointer(FPixelBuffer)^, FPBOSize);
      glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
    end;
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
  end;

  // ---- Async readback of the PREVIOUS frame's mouse pick -------------------
  if FPickHasData then
  begin
    glBindBuffer(GL_PIXEL_PACK_BUFFER, FPickPBOs[FPickIndex xor 1]);
    Mapped := glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, PICK_DATA_BYTES, GL_MAP_READ_BIT);
    if Mapped <> nil then
    begin
      System.Move(Mapped^, FPickData[0], PICK_DATA_BYTES);
      glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
    end;
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    UpdatePickFromData;
  end;

  // ---- Camera (orbit, or the helicopter cockpit view in Heli mode) ------
  // a DIRECTLY CONTROLLED unit (FControlledUnitIdx >= 0)
  // outranks both - the chase camera follows Pos + Heading of the unit
  // FMode sbmHeli keeps the first-person cockpit for the start heli.
  if not ComputeChaseCamera(Eye, Fwd, Right, UpV) then
  begin
    if FMode = sbmHeli then
      ComputeHeliCamera(Eye, Fwd, Right, UpV)
    else
      ComputeCamera(Eye, Fwd, Right, UpV);
  end;
  FCamEye := Eye;
  FCamFwd := Fwd;
  FCamRight := Right;
  FCamUp := UpV;
  TanY := Tan(CAMERA_FOV_Y * 0.5);
  FCamTanY := TanY;
  FCamTanX := TanY * SimW / Max(SimH, 1);

  TB := ComputeToolbar(ViewW, ViewH);
  FParamLock.Acquire;
  try
    MX := FMousePos.X;
    MY := FMousePos.Y;
    BR := FBrushRadius;
    GL := FGroundLevel;
    MatC := FSelectedMaterial;
    SideLocal := FSidebarRight;
  finally
    FParamLock.Release;
  end;
  InfoRect := ComputeInfoRect(ViewW, ViewH, SideLocal);
  if FMode = sbmHeli then
    MM := RectF(0, 0, 0, 0)
  else
    MM := MinimapRect(ViewW, ViewH);
  FOverUI := (MX < 0) or (MY < 0) or (MX > ViewW) or (MY > ViewH)
    or TB.BarRect.Contains(PointF(MX, MY))
    or InfoRect.Contains(PointF(MX, MY))
    or ((MM.Width > 0) and MM.Contains(PointF(MX, MY)));
  // Mouse position in simulation pixels (exact pick pixel)
  PickX := ClampI(Trunc(MX * SimW / Max(ViewW, 1)), 0, SimW - 1);
  PickY := ClampI(Trunc(MY * SimH / Max(ViewH, 1)), 0, SimH - 1);
  // Picking is active while the cursor is over the 3D area (not the toolbar)
  if not FOverUI then
    PickActive := 1
  else
    PickActive := 0;
  // 3D cursor preview sphere at the paint centre. The round brush ring
  // ONLY appears while actually painting / spawning materials - it stays
  // hidden in Mortar and Heli mode (their own crosshair / cockpit is shown),
  // while the Select tool is armed (the box-select replaces painting) and
  // in the dig tool mode (the cyan drag preview replaces it).
  CursorVis := 0;
  CurWX := 0;
  CurWY := 0;
  CurWZ := 0;
  CurR := (BR + 0.35) * VOXEL_WORLD;
  if (PickActive = 1) and (FMode <> sbmHeli) and (FMode <> sbmMortar)
    and (FMode <> sbmDig) and (not FSelectTool)
    and ComputePaintCenter(MatC, GL, CX, CY, CZ) then
  begin
    CursorVis := 1;
    CurWX := FBoxMinX + (CX + 0.5) * VOXEL_WORLD;
    CurWY := FBoxMinY + (CY + 0.5) * VOXEL_WORLD;
    CurWZ := FBoxMinZ + (CZ + 0.5) * VOXEL_WORLD;
  end;

  { Living units are drawn by their procedural SDFs and stamp NO voxels into
    the grid, so there is no persistent armor subset to re-apply; the
    remaining armor records are the ONE-SHOT debris cubes of KillUnit, which
    are applied exactly once per tick (re-stamping them every render frame
    would resurrect cubes that already trickled away). The full stamp list
    is uploaded once per simulation tick by UploadGameBuffers. }

  glUseProgram(FRenderProgram);
  glBindImageTexture(0, FOutputTex, 0, 0, 0, GL_WRITE_ONLY, GL_RGBA8);
  glBindImageTexture(1, FOccTex, 0, 1, 0, GL_READ_ONLY, GL_R8UI);
  glUniform2f(FLocR_Res, SimW, SimH);
  glUniform3f(FLocR_CamPos, Eye.X, Eye.Y, Eye.Z);
  glUniform3f(FLocR_CamFwd, Fwd.X, Fwd.Y, Fwd.Z);
  glUniform3f(FLocR_CamRight, Right.X, Right.Y, Right.Z);
  glUniform3f(FLocR_CamUp, UpV.X, UpV.Y, UpV.Z);
  glUniform2f(FLocR_TanFov, FCamTanX, TanY);
  glUniform1f(FLocR_Time, ATime);
  glUniform1i(FLocR_GroundY, GL);
  glUniform2f(FLocR_MousePix, PickX, PickY);
  glUniform1i(FLocR_PickActive, PickActive);
  glUniform3f(FLocR_CursorPos, CurWX, CurWY, CurWZ);
  glUniform1f(FLocR_CursorRadius, CurR);
  glUniform1i(FLocR_CursorVisible, CursorVis);
  glUniform3i(FLocR_Grid, FGridX, FGridY, FGridZ);
  { Culling uniforms.
    uMaxActiveY - every ray is clipped against the box
      (0,0,0)..(uGridDim.x, uMaxActiveY, uGridDim.z)
    so rays above the tallest structure exit immediately. The value is the
    current max terrain/build/unit height + 4 voxels of headroom, at least
    24, clamped to the grid height. It is recomputed cheaply from the
    heightmap every frame (max over sampled columns) plus the heli altitudes.
    tMax - the raymarch distance limit: 320.0, on big maps at most 380.0,
    with a soft 40-voxel fade into the background so 1024+ worlds do not
    raymarch to the horizon. }
  UpdateMaxActiveY;
  UploadSdfUnits(Eye, Fwd);
  { Track marks + dust puffs of the game layer ring buffers ride their own
    FX SSBO (binding 11) into SRC_RENDER every frame. }
  UploadFxBuffers;
  glUniform1i(FLocR_MaxActiveY, FMaxActiveY);
  glUniform1f(FLocR_TMax, FTMax);
  glUniform1i(FLocR_UnitCount, FSdfUnitCount);
  glDispatchCompute((SimW + 15) div 16, (SimH + 15) div 16, 1);
  glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT or GL_SHADER_STORAGE_BARRIER_BIT or GL_TEXTURE_FETCH_BARRIER_BIT);

  // ---- Queue the pick readback into a PBO -----------------------------------
  glBindBuffer(GL_COPY_READ_BUFFER, FPickBuf);
  glBindBuffer(GL_COPY_WRITE_BUFFER, FPickPBOs[FPickIndex]);
  glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, PICK_DATA_BYTES);
  glBindBuffer(GL_COPY_READ_BUFFER, 0);
  glBindBuffer(GL_COPY_WRITE_BUFFER, 0);
  FPickHasData := True;
  FPickIndex := FPickIndex xor 1;

  // ---- Issue async glGetTexImage into the WRITE PBO (liquid pattern) --------
  WritePBO := FPBOs[FPBOIndex];
  glBindBuffer(GL_PIXEL_PACK_BUFFER, WritePBO);
  glBindTexture(GL_TEXTURE_2D, FOutputTex);
  glGetTexImage(GL_TEXTURE_2D, 0, GL_BGRA, GL_UNSIGNED_BYTE, nil);
  glBindTexture(GL_TEXTURE_2D, 0);
  glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);

  FPBOIndex := FPBOIndex xor 1;
  FPBOHasData := True;
  glUseProgram(0);
end;

{ =============================================================================
  TOOLBAR LAYOUT + HIT-TESTING
  ComputeToolbar is a pure function of (W, H) so the main thread (mouse
  hit-testing) and the worker thread (drawing) always agree on the layout.
============================================================================= }

{ The mortar button carries the SAME base colour as the currently selected
  charge material (Blast = warm orange, Sand = ochre, Water = blue, Oil =
  brown, Lava = red, Nitro = green), brightened by ~18% and shifted
  slightly warmer - the group reads as "these belong together" at one
  glance, and the lighter mortar cap signals "launcher". }
function TSkiaCatlingCommando3D.ChargeBaseColor: TAlphaColor;
var
  MatId, ChargeIdx: Integer;
  R, G, B: Integer;
begin
  // material id of the selected charge (CHARGE_MATS: 0 = Blast). The
  // charge index is main-thread state - take it under the param lock.
  FParamLock.Acquire;
  try
    ChargeIdx := FMortarCharge;
  finally
    FParamLock.Release;
  end;
  MatId := CHARGE_MATS[ChargeIdx];
  case MatId of
    Ord(TMaterialType.mtSand):   begin R := $ED; G := $D5; B := $83; end;
    Ord(TMaterialType.mtWater):  begin R := $40; G := $80; B := $FF; end;
    Ord(TMaterialType.mtOil):    begin R := $7A; G := $5C; B := $2E; end;
    Ord(TMaterialType.mtLava):   begin R := $FF; G := $33; B := $00; end;
    Ord(TMaterialType.mtNitro):  begin R := $00; G := $FF; B := $66; end;
  else
    begin R := $FF; G := $96; B := $40; end; // Blast: warm gunpowder orange
  end;
  { +15..20% brightness, nudged warmer: R+8, G+5, B stays - a hue-shifted
    lighter twin of the charge swatch (never clipping past 255) }
  R := Min(255, (R * 118) div 100 + 8);
  G := Min(255, (G * 118) div 100 + 5);
  B := (B * 112) div 100;
  Result := TAlphaColor($FF000000 or (R shl 16) or (G shl 8) or B);
end;

function TSkiaCatlingCommando3D.ComputeToolbar(W, H: Single): TPowderToolbar;
const
  MARGIN = 8.0;
  GAP = 3.0;
  DOCK_H = 26.0;
  INNER_PAD = 6.0;
  BRUSH_BTN_W = 26.0;
var
  Side: Boolean;
  ContentX, ContentW, Y, RowH, AvailH, X, Third, Half: Single;
  GroupTop, GroupBottom: Single;
  I, Col, Row: Integer;
  procedure AddButton(AKind: TPowderButtonKind; AID: Integer; const R: TRectF);
  begin
    if Result.Count > High(Result.Buttons) then
      Exit;
    Result.Buttons[Result.Count].Kind := AKind;
    Result.Buttons[Result.Count].ID := AID;
    Result.Buttons[Result.Count].Rect := R;
    Result.Count := Result.Count + 1;
  end;
begin
  Result.Count := 0;
  Result.ShowLabels := True;
  Result.BarRect := RectF(0, 0, 0, 0);
  Result.GroupRect := RectF(0, 0, 0, 0);
  if (W < 320) or (H < 200) then
    Exit;

  FParamLock.Acquire;
  try
    Side := FSidebarRight;
  finally
    FParamLock.Release;
  end;

  if Side then
    Result.BarRect := RectF(W - SIDEBAR_WIDTH - MARGIN, MARGIN,
      W - MARGIN, H - MARGIN)
  else
    Result.BarRect := RectF(MARGIN, MARGIN,
      MARGIN + SIDEBAR_WIDTH, H - MARGIN);

  ContentX := Result.BarRect.Left + INNER_PAD;
  ContentW := Result.BarRect.Width - 2 * INNER_PAD;
  Y := Result.BarRect.Top + INNER_PAD;

  // Adaptive row height: 34 rows (1 dock + 17 materials + 1 brush row +
  // 1 reset + 1 select tool + 1 world combo row + 2 mode rows (2x2)
  // + 1 mortar button + 2 charge rows (3 columns) + 2 spawn rows
  // + 1 control row).
  AvailH := Result.BarRect.Height - 2 * INNER_PAD;
  RowH := (AvailH - 33 * GAP) / 34.0;
  if RowH > 26 then
    RowH := 26;
  if RowH < 14 then
    RowH := 14;

  // Row 1: Dock switch button
  AddButton(TPowderButtonKind.bkDock, BTN_DOCK_SWITCH,
    RectF(ContentX, Y, ContentX + ContentW, Y + DOCK_H));
  Y := Y + DOCK_H + GAP;

  // Rows 2..18: the 17 materials vertically stacked
  for I := 0 to MATERIAL_BUTTON_COUNT - 1 do
  begin
    AddButton(TPowderButtonKind.bkMaterial, I,
      RectF(ContentX, Y, ContentX + ContentW, Y + RowH));
    Y := Y + RowH + GAP;
  end;

  Y := Y + 4; // extra gap before brush row

  // Brush row: [-]  [Brush: N]  [+]
  AddButton(TPowderButtonKind.bkBrushMinus, BTN_BRUSH_MINUS,
    RectF(ContentX, Y, ContentX + BRUSH_BTN_W, Y + RowH));
  AddButton(TPowderButtonKind.bkBrushPlus, BTN_BRUSH_PLUS,
    RectF(ContentX + ContentW - BRUSH_BTN_W, Y,
      ContentX + ContentW, Y + RowH));
  Y := Y + RowH + GAP;

  // Reset: rebuilds the battlefield and draws a NEW random arena variant
  AddButton(TPowderButtonKind.bkReset, BTN_RESET,
    RectF(ContentX, Y, ContentX + ContentW, Y + RowH));
  Y := Y + RowH + GAP;

  { ---- GAME section (compact, same dark style) --------------------------- }
  Y := Y + 3;

  { SELECT row - the combined Select / Shoot tool (left, ~72% of the width)
    with the compact DIG button (right, ~28%) DIRECTLY beside it. Select
    arms the selection mode IMMEDIATELY (FSelectTool := True / FMode stays
    sbmBuild - one click is enough, no second button); Dig orders the
    selected catlings to shovel (BTN_DIG, same row height but smaller
    width so the pair reads as one command group). Both rects are shared
    by HitTestToolbar / ToolbarClicked / DrawHUD. }
  AddButton(TPowderButtonKind.bkSelect, BTN_SELECT_SHOOT,
    RectF(ContentX, Y, ContentX + ContentW * 0.70, Y + RowH));
  AddButton(TPowderButtonKind.bkDig, BTN_DIG,
    RectF(ContentX + ContentW * 0.72, Y,
      ContentX + ContentW, Y + RowH));
  Y := Y + RowH + GAP;

  // World size combo row: one compact closed row - [-] on the left,
  // the active size label centred, [+] on the right, in the same dark
  // style as the brush row. Clicking the label field (BTN_WORLD_COMBO)
  // opens the scrollable dropdown list over the play field (DrawWorldCombo).
  AddButton(TPowderButtonKind.bkWorld, BTN_WORLD_FIRST,
    RectF(ContentX, Y, ContentX + BRUSH_BTN_W, Y + RowH));
  AddButton(TPowderButtonKind.bkWorld, BTN_WORLD_COMBO,
    RectF(ContentX + BRUSH_BTN_W + 2, Y,
      ContentX + ContentW - BRUSH_BTN_W - 2, Y + RowH));
  AddButton(TPowderButtonKind.bkWorld, BTN_WORLD_FIRST + 1,
    RectF(ContentX + ContentW - BRUSH_BTN_W, Y,
      ContentX + ContentW, Y + RowH));
  Y := Y + RowH + GAP;

  // Mode rows: Build/RTS | Mortar / Heli | Only Build (2x2)
  Half := (ContentW - 2) / 2;
  for I := 0 to 3 do
  begin
    Col := I mod 2;
    Row := I div 2;
    AddButton(TPowderButtonKind.bkMode, BTN_MODE_FIRST + I,
      RectF(ContentX + Col * (Half + 2), Y + Row * (RowH + GAP),
        ContentX + Col * (Half + 2) + Half, Y + Row * (RowH + GAP) + RowH));
  end;
  Y := Y + 2 * RowH + 2 * GAP;

  { MORTAR GROUP - the mortar button sits DIRECTLY ABOVE the charge row as
    one connected group with a small shared frame. The group occupies three
    rows: the mortar button (full width) on top, then the 3x2 charge grid
    underneath - HitTestToolbar reads the very same rects, and DrawHUD
    paints the common frame + the colour coupling. }
  GroupTop := Y - 2;                       // frame overhang of the group
  AddButton(TPowderButtonKind.bkMortarGroup, BTN_MORTAR_GROUP,
    RectF(ContentX, Y, ContentX + ContentW, Y + RowH));
  Y := Y + RowH + 2;                       // tight inner gap (group look)
  // Mortar charges: Blast | Sand | Water / Oil | Lava | Nitro (3x2)
  Third := (ContentW - 4) / 3;
  for I := 0 to BTN_CHARGE_COUNT - 1 do
  begin
    Col := I mod 3;
    Row := I div 3;
    AddButton(TPowderButtonKind.bkCharge, BTN_CHARGE_FIRST + I,
      RectF(ContentX + Col * (Third + 2), Y + Row * (RowH + 2),
        ContentX + Col * (Third + 2) + Third, Y + Row * (RowH + 2) + RowH));
  end;
  Y := Y + 2 * RowH + 2 * 2;
  GroupBottom := Y - 2;
  Result.GroupRect := RectF(ContentX - 2, GroupTop, ContentX + ContentW + 2,
    GroupBottom);

  // Spawn row: Tank + | Catling + | Heli +  (three spawns)
  AddButton(TPowderButtonKind.bkSpawn, BTN_SPAWN_TANK,
    RectF(ContentX, Y, ContentX + Half, Y + RowH));
  AddButton(TPowderButtonKind.bkSpawn, BTN_SPAWN_SOLDIER,
    RectF(ContentX + Half + 2, Y, ContentX + ContentW, Y + RowH));
  Y := Y + RowH + 2;
  AddButton(TPowderButtonKind.bkSpawn, BTN_SPAWN_HELI,
    RectF(ContentX, Y, ContentX + ContentW, Y + RowH));
  // Control button: take over the selected unit (like hotkey F)
  Y := Y + RowH + 2;
  AddButton(TPowderButtonKind.bkControl, BTN_CONTROL_UNIT,
    RectF(ContentX, Y, ContentX + ContentW, Y + RowH));
  Y := Y + RowH + GAP;
end;

function TSkiaCatlingCommando3D.HitTestToolbar(X, Y, W, H: Single): Integer;
var
  TB: TPowderToolbar;
  I: Integer;
begin
  Result := -1;
  TB := ComputeToolbar(W, H);
  for I := 0 to TB.Count - 1 do
    if TB.Buttons[I].Rect.Contains(PointF(X, Y)) then
      Exit(TB.Buttons[I].ID);
end;

{ Hit-tests the OPEN world size dropdown: rows of the scrollable list
  return 1000 + preset index; a click outside the list closes it again
  (handled in ToolbarClicked / MouseDown). The geometric layout mirrors
  DrawWorldCombo exactly (same row metrics). }
function TSkiaCatlingCommando3D.HitTestWorldCombo(X, Y, W, H: Single; Fallback: Integer): Integer;
const
  ROW_H = 22.0;
  LIST_W = 150.0;
var
  TB: TPowderToolbar;
  ComboRect, ListRect: TRectF;
  I, Row, First: Integer;
begin
  Result := Fallback;
  if not FWorldComboOpen then
    Exit;
  TB := ComputeToolbar(W, H);
  if TB.Count = 0 then
    Exit;
  ComboRect := RectF(0, 0, 0, 0);
  for I := 0 to TB.Count - 1 do
    if TB.Buttons[I].ID = BTN_WORLD_COMBO then
    begin
      ComboRect := TB.Buttons[I].Rect;
      Break;
    end;
  if ComboRect.Width <= 0 then
    Exit;
  ListRect := RectF(TB.BarRect.Left + 6, ComboRect.Bottom + 4,
    TB.BarRect.Left + 6 + LIST_W, ComboRect.Bottom + 4 + ROW_H * WORLD_COMBO_ROWS);
  if not ListRect.Contains(PointF(X, Y)) then
  begin
    // click outside the open list = close it, keep nothing else armed
    Result := -2;
    Exit;
  end;
  First := FWorldComboScroll;
  if First < 0 then
    First := 0;
  if First > WORLD_PRESET_COUNT - WORLD_COMBO_ROWS then
    First := WORLD_PRESET_COUNT - WORLD_COMBO_ROWS;
  Row := Trunc((Y - ListRect.Top) / ROW_H);
  I := First + Row;
  if (I >= 0) and (I < WORLD_PRESET_COUNT) then
    Result := 1000 + I; // dropdown row id (see ToolbarClicked)
end;

procedure TSkiaCatlingCommando3D.ToolbarClicked(ID: Integer);
begin
  if ID = -2 then
  begin
    // click outside the open world combo: just close it
    FWorldComboOpen := False;
    Exit;
  end;
  if ID < 0 then
    Exit;
  if ID < MATERIAL_BUTTON_COUNT then
  begin
    FSelectedMaterial := MATERIAL_BUTTONS[ID].Mat;
    FSelectTool := False;
    if FPendingGameMode = 4 then
      FPendingGameMode := 0;
  end

  else if ID = BTN_BRUSH_MINUS then
  begin
    FBrushRadius := ClampI(FBrushRadius - 1, 1, 10);
  end
  else if ID = BTN_BRUSH_PLUS then
  begin
    FBrushRadius := ClampI(FBrushRadius + 1, 1, 10);
  end
  else if ID = BTN_RESET then
  begin
    // RESET = fresh battle: clear the box, rebuild the battlefield and let
    // the arena preset draw a NEW random terrain variant.
    FPendingClear := True;
    FPendingPreset := 1 + Ord(TPowder3DPreset.pdArena);
    FPainting := False;
  end
  else if ID = BTN_DOCK_SWITCH then
  begin
    FSidebarRight := not FSidebarRight;
    FPainting := False;
    FOrbiting := False;
  end
  else if ID = BTN_WORLD_COMBO then
  begin
    // open / close the world size dropdown (rendered over the play field;
    // the rows themselves are hit-tested against the open list)
    FWorldComboOpen := not FWorldComboOpen;
    FPainting := False;
  end
  else if (ID >= 1000) and (ID < 1000 + WORLD_PRESET_COUNT) then
  begin
    // dropdown row click: pick that world size and close the list
    FPendingWorldSize := ID - 1000;
    FWorldComboOpen := False;
    FPainting := False;
  end
  else if ID = BTN_WORLD_FIRST then
  begin
    // [-] of the world combo row: previous preset
    FPendingWorldSize := (FGridPreset + WORLD_PRESET_COUNT - 1) mod WORLD_PRESET_COUNT;
    FPainting := False;
  end
  else if ID = BTN_WORLD_FIRST + 1 then
  begin
    // [+] of the world combo row: next preset
    FPendingWorldSize := (FGridPreset + 1) mod WORLD_PRESET_COUNT;
    FPainting := False;
  end
  else if (ID >= BTN_MODE_FIRST) and (ID <= BTN_MODE_FIRST + 3) then
  begin
    FPendingGameMode := ID - BTN_MODE_FIRST;
    FPainting := False;
  end
  else if ID = BTN_SELECT_SHOOT then
  begin
    { ONE click on Select arms the selection mode IMMEDIATELY - FSelectTool
      turns on (and stays on until another tool needs the left button), the
      mode switches to Build/RTS so the click is never swallowed by Mortar /
      Heli / Only Build. A repeat click simply KEEPS it armed. }
    FSelectTool := True;
    FPendingGameMode := 0; // sbmBuild = Build/RTS (select + orders active)
    FPainting := False;
  end
  else if ID = BTN_DIG then
  begin
    { "Dig" arms the DIG TOOL TARGET MODE (FMode = sbmDig) - the button stays
      highlighted until a hide-hole / tunnel order was actually set or Esc
      / a right click cancels it. A short left click on the play field
      orders a hide hole at the pick, a left drag orders a tunnel from the
      pressed start to the released end point (thin cyan preview line while
      dragging - see DrawGameOverlay). }
    FPendingGameMode := 4;  // sbmDig (ordinal of the dig tool mode)
    FSelectTool := True;   // keep the selection usable inside the mode
    FPainting := False;
  end
  else if (ID >= BTN_CHARGE_FIRST) and (ID <= BTN_CHARGE_FIRST + BTN_CHARGE_COUNT - 1) then
  begin
    // mortar charge selection (applied by the worker each tick)
    FMortarCharge := ID - BTN_CHARGE_FIRST;
    FPendingMortarCharge := FMortarCharge;
  end
  else if ID = BTN_SPAWN_TANK then
    FPendingSpawnUnit := 1
  else if ID = BTN_SPAWN_SOLDIER then
    FPendingSpawnUnit := 2
  else if ID = BTN_SPAWN_HELI then
    // "Heli +" - a fresh player heli over the base
    FPendingSpawnUnit := 3
  else if ID = BTN_CONTROL_UNIT then
  begin
    // take over the selected unit / release it (hotkey F)
    FPendingControlToggle := True;
    FPainting := False;
  end
  else if ID = BTN_MORTAR_GROUP then
  begin
    // the mortar button of the charge group switches into
    // the Mortar mode (same as F2 / the mode row), keeping the charge
    FPendingGameMode := 1;
    FPainting := False;
  end;
end;

{ =============================================================================
  SKIA HUD (drawn in RenderEffect on the worker thread)
============================================================================= }

procedure TSkiaCatlingCommando3D.DrawHUD(const ACanvas: ISkCanvas; ViewW, ViewH: Integer);
var
  TB: TPowderToolbar;
  I, HoverID: Integer;
  Btn: TPowderButton;
  Paint: ISkPaint;
  Font, SmallFont, MatFont: ISkFont;
  Typeface: ISkTypeface;
  SelMat: TMaterialType;
  BR: Integer;
  MX, MY: Single;
  Txt, DockLabel: string;
  TW: Single;
  SideRight: Boolean;
  ModeL: TSandboxMode;
  GP: Integer;
  InfoRect, SwatchRect, CaptionRect: TRectF;
  BrushMinusRect, BrushPlusRect: TRectF;
  IcoR: TRectF;
  SwatchColor: TAlphaColor;
  SelTool: Boolean;
  ChargeL: Integer;
  DigActive: Boolean;   // Dig button highlight state
  LastPathText: string;
  CU: TSbxUnit;
  { Operational state of the own ROCKET SILO - greys the Mortar button + the
      sbmMortar mode button out and feeds the status hint "SILO LOST" while
      the silo is destroyed. }
  SiloOK: Boolean;
begin
  FParamLock.Acquire;
  try
    SelMat := FSelectedMaterial;
    BR := FBrushRadius;
    MX := FMousePos.X;
    MY := FMousePos.Y;
    SideRight := FSidebarRight;
    ModeL := FMode;
    GP := FGridPreset;
    SelTool := FSelectTool;
    ChargeL := FMortarCharge;
    { The Dig button glows while the dig TOOL target mode is the active mode
      (waiting for the click / drag) or while any selected catling is
      actively digging right now. }
    DigActive := (ModeL = sbmDig) or FGame.AnySelectedCatlingDigging;
  finally
    FParamLock.Release;
  end;
  // Status feedback: was the last move order routed or not?
  if FGame.LastPathFound then
    LastPathText := Format('last path %d wp', [FGame.LastPathLen])
  else
    LastPathText := 'no path';
  { Own rocket silo state (worker thread - the HUD and the pending mode gate
      share it; DrawGameOverlay is drawn on this thread, the mouse-side
      clicks only set pending flags that the worker checks inside
      ApplyPendingGameActions). }
  SiloOK := FGame.SiloIntact(0);
  HoverID := HitTestToolbar(MX, MY, ViewW, ViewH);

  Typeface := TSkTypeface.MakeDefault;
  Font := TSkFont.Create(Typeface, 12);
  SmallFont := TSkFont.Create(Typeface, 9);
  MatFont := TSkFont.Create(Typeface, 12.5);
  Paint := TSkPaint.Create(TSkPaintStyle.Fill);
  Paint.AntiAlias := True;

  // ---- Info panel (shifts right when sidebar is docked left) -----------------
  InfoRect := ComputeInfoRect(ViewW, ViewH, SideRight);
  Paint.Color := $C0101420;
  ACanvas.DrawRoundRect(InfoRect, 6, 6, Paint);
  Paint.Color := TAlphaColors.White;
  ACanvas.DrawSimpleText(Format('Catling Command | Skia + OpenGL 4.3 | 3D Falling Sand %dx%dx%d | %d FPS',
    [FGridX, FGridY, FGridZ, GetRealFPS]), InfoRect.Left + 8, 24, Font, Paint);
  Paint.Color := $FFB8C4D8;
  case ModeL of
    sbmBuild:
    begin
      // The status line also reports how many units are selected and
      // whether the last move order found an A* path (and its length).
      if SelTool then
      begin
        if FGame.AnySelectedCatlingDigging then
          Txt := Format('SELECT/SHOOT | DIGGING | sel %d | %s | You %d / AI %d',
            [FGame.SelectedCount, LastPathText, FGame.PlayerUnitCount, FGame.EnemyUnitCount])
        else
          Txt := Format('SELECT/SHOOT | sel %d | %s | You %d / AI %d',
            [FGame.SelectedCount, LastPathText, FGame.PlayerUnitCount, FGame.EnemyUnitCount]);
      end
      else
        Txt := Format('%s brush %d | sel %d | %s | Shift+LMB select | RMB order | You %d / AI %d',
          [GetMaterialName(SelMat), BR, FGame.SelectedCount, LastPathText,
           FGame.PlayerUnitCount, FGame.EnemyUnitCount]);
    end;
    sbmMortar:
    begin
      { The ROCKET SILO gates the mortar - the mortar button / mode stay locked
        (greyed out, see the button painters) and the status line clearly
        says "SILO LOST" while the own silo is destroyed; a Reset / new
        arena rebuilds it. }
      if SiloOK then
        Txt := Format('MORTAR | charge: %s | LMB fire | silo OK | You %d / AI %d',
          [CHARGE_CAPTIONS[ChargeL], FGame.PlayerUnitCount, FGame.EnemyUnitCount])
      else
        Txt := Format('MORTAR | charge: %s | SILO LOST - rebuild the silo! | You %d / AI %d',
          [CHARGE_CAPTIONS[ChargeL], FGame.PlayerUnitCount, FGame.EnemyUnitCount]);
    end;
    sbmHeli:
    begin
      // the heli is always available - the respawn does not depend on
      // a standing heli pad module.
      if FGame.Heli.Alive then
        Txt := Format('HELI | WASD fly Q/E up-down P/O throttle R rockets | HP %d/%d',
          [FGame.Heli.HP, FGame.Heli.MaxHP])
      else
        Txt := 'HELI DOWN - respawning at base...';
    end;
    sbmDig:
    begin
      { The DIG TOOL target mode - a short left click orders a hide hole, a left
        drag orders a tunnel from start to end; Esc or a right click
        cancels the mode without an order. }
      Txt := Format('DIG TOOL | LMB click = hide hole | LMB drag = tunnel | sel %d catlings | Esc / RMB cancel',
        [FGame.SelectedCount]);
    end;
  else
  begin
    // Only Build: enemy AI, spawns and fire are completely off
    Txt := 'ONLY BUILD | no AI, no spawns, no shelling | build + physics | F1-F4 mode';
  end;
  end;
  { Direct-control status line replaces the mode line while a unit is taken
      over - the player sees WHICH unit they steer plus the BURIED warning
      of a stuck tank. }
  if FGame.ControlledUnitIdx >= 0 then
  begin
    CU := FGame.ControlledUnit;
    if CU <> nil then
    begin
      if (CU.Kind = sukTank) and CU.Buried then
        Txt := Format('CONTROL %s | BURIED - catlings must dig it free! | HP %d/%d',
          [TSbxUnit.KindName(CU.Kind), CU.Alive, CU.Total])
      else if CU.Kind = sukSoldier then
        Txt := Format('CONTROL Catling | WASD walk | LMB laser | RMB/E dig | V freak-out/vomit',
          [])
      else if CU.Kind = sukTank then
        Txt := 'CONTROL Tank | WASD drive | mouse = turret | LMB cannon'
      else
        Txt := 'CONTROL Heli | WASD fly | Q/E down-up | LMB laser';
      Paint.Color := $FF7FE0FF;
      ACanvas.DrawSimpleText(Txt, InfoRect.Left + 8, 45, SmallFont, Paint);
      Paint.Color := $FFB8C4D8;
    end
    else
      ACanvas.DrawSimpleText(Txt, InfoRect.Left + 8, 45, SmallFont, Paint);
  end
  else
    ACanvas.DrawSimpleText(Txt, InfoRect.Left + 8, 45, SmallFont, Paint);

  // ---- Vertical sidebar -------------------------------------------------------
  TB := ComputeToolbar(ViewW, ViewH);
  if TB.Count = 0 then
    Exit;

  Paint.Color := $E80B0E18;
  ACanvas.DrawRoundRect(TB.BarRect, 8, 8, Paint);
  { The shared frame around the mortar button + the charge row marks them as
    ONE group; the frame takes the warm tone of the selected charge
    (slightly dimmed so the buttons stay dominant). }
  if TB.GroupRect.Width > 0 then
  begin
    Paint.Style := TSkPaintStyle.Stroke;
    Paint.StrokeWidth := 1.4;
    Paint.Color := $A06A5030;
    ACanvas.DrawRoundRect(TB.GroupRect, 5, 5, Paint);
    Paint.Style := TSkPaintStyle.Fill;
  end;

  BrushMinusRect := RectF(0, 0, 0, 0);
  BrushPlusRect := RectF(0, 0, 0, 0);

  for I := 0 to TB.Count - 1 do
  begin
    Btn := TB.Buttons[I];
    case Btn.Kind of
      TPowderButtonKind.bkDock:
      begin
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := $FF232C3C;
        ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
        if Btn.ID = HoverID then
        begin
          Paint.Style := TSkPaintStyle.Stroke;
          Paint.StrokeWidth := 1.5;
          Paint.Color := $A0FFFFFF;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
        end;
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := $FFE6ECF5;
        if SideRight then
          DockLabel := '<< Dock Left'
        else
          DockLabel := 'Dock Right >>';
        TW := SmallFont.MeasureText(DockLabel);
        ACanvas.DrawSimpleText(DockLabel,
          Btn.Rect.Left + (Btn.Rect.Width - TW) * 0.5,
          Btn.Rect.Top + (Btn.Rect.Height + 9) * 0.5,
          SmallFont, Paint);
      end;

      TPowderButtonKind.bkMaterial:
      begin
        // Card background
        if MATERIAL_BUTTONS[Btn.ID].Mat = SelMat then
        begin
          Paint.Style := TSkPaintStyle.Fill;
          Paint.Color := $FF26334A;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
          Paint.Style := TSkPaintStyle.Stroke;
          Paint.StrokeWidth := 1.5;
          Paint.Color := $FFE0E8F5;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
        end
        else
        begin
          Paint.Style := TSkPaintStyle.Fill;
          Paint.Color := $FF18202E;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
          if Btn.ID = HoverID then
          begin
            Paint.Style := TSkPaintStyle.Stroke;
            Paint.StrokeWidth := 1.2;
            Paint.Color := $80FFFFFF;
            ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
          end;
        end;

        // Swatch (14x14 rounded square, left side of card)
        SwatchRect := RectF(
          Btn.Rect.Left + 6,
          Btn.Rect.Top + (Btn.Rect.Height - 14) / 2,
          Btn.Rect.Left + 20,
          Btn.Rect.Top + (Btn.Rect.Height + 14) / 2);
        SwatchColor := MATERIAL_BUTTONS[Btn.ID].Swatch;
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := SwatchColor;
        ACanvas.DrawRoundRect(SwatchRect, 3, 3, Paint);
        // 1px border: darker for light swatches, subtle white for dark
        Paint.Style := TSkPaintStyle.Stroke;
        Paint.StrokeWidth := 1;
        if IsLightColor(SwatchColor) then
          Paint.Color := $C0202830
        else
          Paint.Color := $60FFFFFF;
        ACanvas.DrawRoundRect(SwatchRect, 3, 3, Paint);

        // Full material name, right of swatch
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := $FFF2F6FC;
        CaptionRect := RectF(SwatchRect.Right + 6, Btn.Rect.Top,
          Btn.Rect.Right - 4, Btn.Rect.Bottom);
        Txt := GetMaterialName(MATERIAL_BUTTONS[Btn.ID].Mat);
        ACanvas.DrawSimpleText(Txt, CaptionRect.Left,
          CaptionRect.Top + (CaptionRect.Height + 11) * 0.5 - 1,
          MatFont, Paint);
      end;

      TPowderButtonKind.bkBrushMinus:
      begin
        BrushMinusRect := Btn.Rect;
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := $FF232C3C;
        ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
        if Btn.ID = HoverID then
        begin
          Paint.Style := TSkPaintStyle.Stroke;
          Paint.StrokeWidth := 1.5;
          Paint.Color := $A0FFFFFF;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
        end;
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := $FFE6ECF5;
        TW := MatFont.MeasureText('-');
        ACanvas.DrawSimpleText('-',
          Btn.Rect.Left + (Btn.Rect.Width - TW) * 0.5,
          Btn.Rect.Top + (Btn.Rect.Height + 11) * 0.5,
          MatFont, Paint);
      end;

      TPowderButtonKind.bkBrushPlus:
      begin
        BrushPlusRect := Btn.Rect;
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := $FF232C3C;
        ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
        if Btn.ID = HoverID then
        begin
          Paint.Style := TSkPaintStyle.Stroke;
          Paint.StrokeWidth := 1.5;
          Paint.Color := $A0FFFFFF;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
        end;
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := $FFE6ECF5;
        TW := MatFont.MeasureText('+');
        ACanvas.DrawSimpleText('+',
          Btn.Rect.Left + (Btn.Rect.Width - TW) * 0.5,
          Btn.Rect.Top + (Btn.Rect.Height + 11) * 0.5,
          MatFont, Paint);
      end;

      TPowderButtonKind.bkReset:
      begin
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := $FF232C3C;
        ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
        if Btn.ID = HoverID then
        begin
          Paint.Style := TSkPaintStyle.Stroke;
          Paint.StrokeWidth := 1.5;
          Paint.Color := $A0FFFFFF;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
        end;
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := $FFE6ECF5;
        TW := MatFont.MeasureText('Reset');
        ACanvas.DrawSimpleText('Reset',
          Btn.Rect.Left + (Btn.Rect.Width - TW) * 0.5,
          Btn.Rect.Top + (Btn.Rect.Height + 11) * 0.5,
          MatFont, Paint);
      end;

      TPowderButtonKind.bkWorld:
      begin
        // world combo row: [-] / active size label / [+], all in the
        // same dark card style as the brush row. The middle field opens the
        // dropdown list (DrawWorldCombo renders it over the play field).
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := $FF232C3C;
        ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
        if Btn.ID = HoverID then
        begin
          Paint.Style := TSkPaintStyle.Stroke;
          Paint.StrokeWidth := 1.5;
          Paint.Color := $A0FFFFFF;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
        end;
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := $FFE6ECF5;
        if Btn.ID = BTN_WORLD_FIRST then
          Txt := '-'
        else if Btn.ID = BTN_WORLD_FIRST + 1 then
          Txt := '+'
        else
        begin
          // closed combo: active size + a small dropdown arrow
          Txt := WORLD_CAPTIONS[GP];
          TW := SmallFont.MeasureText(Txt);
          ACanvas.DrawSimpleText(Txt,
            Btn.Rect.Left + (Btn.Rect.Width - TW - 10) * 0.5,
            Btn.Rect.Top + (Btn.Rect.Height + 9) * 0.5,
            SmallFont, Paint);
          Paint.Style := TSkPaintStyle.Stroke;
          Paint.StrokeWidth := 1.2;
          Paint.Color := $FFE6ECF5;
          // small triangle pointing down
          ACanvas.DrawLine(
            PointF(Btn.Rect.Right - 14, Btn.Rect.Top + Btn.Rect.Height * 0.4),
            PointF(Btn.Rect.Right - 10, Btn.Rect.Top + Btn.Rect.Height * 0.4), Paint);
          ACanvas.DrawLine(
            PointF(Btn.Rect.Right - 10, Btn.Rect.Top + Btn.Rect.Height * 0.4),
            PointF(Btn.Rect.Right - 12, Btn.Rect.Top + Btn.Rect.Height * 0.6), Paint);
          ACanvas.DrawLine(
            PointF(Btn.Rect.Right - 12, Btn.Rect.Top + Btn.Rect.Height * 0.6),
            PointF(Btn.Rect.Right - 14, Btn.Rect.Top + Btn.Rect.Height * 0.4), Paint);
          Paint.Style := TSkPaintStyle.Fill;
          Txt := ''; // drawn the label already - skip the shared text output
        end;
        if Txt <> '' then
        begin
          TW := MatFont.MeasureText(Txt);
          ACanvas.DrawSimpleText(Txt,
            Btn.Rect.Left + (Btn.Rect.Width - TW) * 0.5,
            Btn.Rect.Top + (Btn.Rect.Height + 11) * 0.5,
            MatFont, Paint);
        end;
      end;

      TPowderButtonKind.bkSelect:
      begin
        // combined Select / Shoot command tool (toggle). Active = highlighted
        // like the selected material.
        Paint.Style := TSkPaintStyle.Fill;
        if SelTool then
        begin
          Paint.Color := $FF26334A;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
          Paint.Style := TSkPaintStyle.Stroke;
          Paint.StrokeWidth := 1.5;
          Paint.Color := $FFE0E8F5;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
        end
        else
        begin
          Paint.Color := $FF232C3C;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
          if Btn.ID = HoverID then
          begin
            Paint.Style := TSkPaintStyle.Stroke;
            Paint.StrokeWidth := 1.5;
            Paint.Color := $A0FFFFFF;
            ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
          end;
        end;
        // drawn icon: small selection square with a crosshair inside
        IcoR := RectF(Btn.Rect.Left + 7,
          Btn.Rect.Top + (Btn.Rect.Height - 13) * 0.5,
          Btn.Rect.Left + 20,
          Btn.Rect.Top + (Btn.Rect.Height + 13) * 0.5);
        Paint.Style := TSkPaintStyle.Stroke;
        Paint.StrokeWidth := 1.5;
        Paint.Color := $FF7FE0FF;
        ACanvas.DrawRect(IcoR, Paint);
        // crosshair through the icon centre (gaps around the centre dot)
        ACanvas.DrawLine(
          PointF(IcoR.Left, IcoR.CenterPoint.Y),
          PointF(IcoR.Left + 4, IcoR.CenterPoint.Y), Paint);
        ACanvas.DrawLine(
          PointF(IcoR.Right - 4, IcoR.CenterPoint.Y),
          PointF(IcoR.Right, IcoR.CenterPoint.Y), Paint);
        ACanvas.DrawLine(
          PointF(IcoR.CenterPoint.X, IcoR.Top),
          PointF(IcoR.CenterPoint.X, IcoR.Top + 4), Paint);
        ACanvas.DrawLine(
          PointF(IcoR.CenterPoint.X, IcoR.Bottom - 4),
          PointF(IcoR.CenterPoint.X, IcoR.Bottom), Paint);
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := $FF7FE0FF;
        ACanvas.DrawCircle(IcoR.CenterPoint, 1.6, Paint);
        // label
        Paint.Color := $FFE6ECF5;
        Txt := 'Select';
        TW := MatFont.MeasureText(Txt);
        ACanvas.DrawSimpleText(Txt,
          IcoR.Right + 8,
          Btn.Rect.Top + (Btn.Rect.Height + 11) * 0.5,
          MatFont, Paint);
      end;

      TPowderButtonKind.bkDig:
      begin
        { The compact "Dig" button beside Select - a small shovel glyph plus the
          label. Highlighted while the dig order is armed (waiting for the
          field click) or while selected catlings are actively digging. Same
          dark card style, just narrower. }
        Paint.Style := TSkPaintStyle.Fill;
        if DigActive then
        begin
          Paint.Color := $FF26334A;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
          Paint.Style := TSkPaintStyle.Stroke;
          Paint.StrokeWidth := 1.5;
          Paint.Color := $FFE0E8F5;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
        end
        else
        begin
          Paint.Color := $FF232C3C;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
          if Btn.ID = HoverID then
          begin
            Paint.Style := TSkPaintStyle.Stroke;
            Paint.StrokeWidth := 1.5;
            Paint.Color := $A0FFFFFF;
            ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
          end;
        end;
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := $FFE8B050;
        { small shovel glyph: handle line + blade triangle }
        IcoR := RectF(Btn.Rect.Left + 4,
          Btn.Rect.Top + (Btn.Rect.Height - 11) * 0.5,
          Btn.Rect.Left + 14,
          Btn.Rect.Top + (Btn.Rect.Height + 11) * 0.5);
        Paint.Style := TSkPaintStyle.Stroke;
        Paint.StrokeWidth := 1.4;
        ACanvas.DrawLine(
          PointF(IcoR.Left + 2, IcoR.Bottom - 2),
          PointF(IcoR.Right - 2, IcoR.Top + 2), Paint);
        Paint.Style := TSkPaintStyle.Fill;
        ACanvas.DrawCircle(PointF(IcoR.Right - 2, IcoR.Top + 2), 2.0, Paint);
        Paint.Color := $FFE6ECF5;
        Txt := 'Dig';
        TW := SmallFont.MeasureText(Txt);
        ACanvas.DrawSimpleText(Txt,
          IcoR.Right + 3,
          Btn.Rect.Top + (Btn.Rect.Height + 9) * 0.5,
          SmallFont, Paint);
        Paint.Style := TSkPaintStyle.Fill;
      end;

      TPowderButtonKind.bkCharge:
      begin
        // mortar charge cell; the selected charge is highlighted
        Paint.Style := TSkPaintStyle.Fill;
        if Btn.ID - BTN_CHARGE_FIRST = ChargeL then
        begin
          Paint.Color := $FF26334A;
          ACanvas.DrawRoundRect(Btn.Rect, 3, 3, Paint);
          Paint.Style := TSkPaintStyle.Stroke;
          Paint.StrokeWidth := 1.4;
          Paint.Color := $FFE0E8F5;
          ACanvas.DrawRoundRect(Btn.Rect, 3, 3, Paint);
        end
        else
        begin
          Paint.Color := $FF232C3C;
          ACanvas.DrawRoundRect(Btn.Rect, 3, 3, Paint);
          if Btn.ID = HoverID then
          begin
            Paint.Style := TSkPaintStyle.Stroke;
            Paint.StrokeWidth := 1.2;
            Paint.Color := $80FFFFFF;
            ACanvas.DrawRoundRect(Btn.Rect, 3, 3, Paint);
          end;
        end;
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := $FFE6ECF5;
        Txt := CHARGE_CAPTIONS[Btn.ID - BTN_CHARGE_FIRST];
        TW := SmallFont.MeasureText(Txt);
        ACanvas.DrawSimpleText(Txt,
          Btn.Rect.Left + (Btn.Rect.Width - TW) * 0.5,
          Btn.Rect.Top + (Btn.Rect.Height + 9) * 0.5,
          SmallFont, Paint);
      end;

      TPowderButtonKind.bkMode:
      begin
        { The MORTAR mode button is LOCKED while the own rocket silo is destroyed -
          it is greyed out (dimmed card, no hover highlight) and
          ApplyPendingGameActions rejects entering sbmMortar anyway; the
          status line shows "SILO LOST". }
        if (Btn.ID - BTN_MODE_FIRST = Ord(sbmMortar)) and (not SiloOK) then
        begin
          Paint.Style := TSkPaintStyle.Fill;
          Paint.Color := $FF161A22;   // dimmed "locked" card
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
          Paint.Color := $FF5A6270;   // dimmed text
          Txt := MODE_CAPTIONS[Btn.ID - BTN_MODE_FIRST];
          TW := SmallFont.MeasureText(Txt);
          ACanvas.DrawSimpleText(Txt,
            Btn.Rect.Left + (Btn.Rect.Width - TW) * 0.5,
            Btn.Rect.Top + (Btn.Rect.Height + 9) * 0.5,
            SmallFont, Paint);
        end
        else
        begin
          Paint.Style := TSkPaintStyle.Fill;
          if Btn.ID - BTN_MODE_FIRST = Ord(ModeL) then
          begin
            // active mode: highlighted like the selected material
            Paint.Color := $FF26334A;
            ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
            Paint.Style := TSkPaintStyle.Stroke;
            Paint.StrokeWidth := 1.5;
            Paint.Color := $FFE0E8F5;
            ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
          end
          else
          begin
            Paint.Color := $FF232C3C;
            ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
            if Btn.ID = HoverID then
            begin
              Paint.Style := TSkPaintStyle.Stroke;
              Paint.StrokeWidth := 1.5;
              Paint.Color := $A0FFFFFF;
              ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
            end;
          end;
          Paint.Style := TSkPaintStyle.Fill;
          Paint.Color := $FFE6ECF5;
          Txt := MODE_CAPTIONS[Btn.ID - BTN_MODE_FIRST];
          TW := SmallFont.MeasureText(Txt);
          ACanvas.DrawSimpleText(Txt,
            Btn.Rect.Left + (Btn.Rect.Width - TW) * 0.5,
            Btn.Rect.Top + (Btn.Rect.Height + 9) * 0.5,
            SmallFont, Paint);
        end;
      end;

      TPowderButtonKind.bkSpawn:
      begin
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := $FF232C3C;
        ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
        if Btn.ID = HoverID then
        begin
          Paint.Style := TSkPaintStyle.Stroke;
          Paint.StrokeWidth := 1.5;
          Paint.Color := $A0FFFFFF;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
        end;
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := $FFE6ECF5;
        if Btn.ID = BTN_SPAWN_TANK then
          Txt := 'Tank +'
        else if Btn.ID = BTN_SPAWN_HELI then
          Txt := 'Heli +'       // the heli spawn button
        else
          Txt := 'Catling +';   // the infantry (catling) spawn button
        TW := SmallFont.MeasureText(Txt);
        ACanvas.DrawSimpleText(Txt,
          Btn.Rect.Left + (Btn.Rect.Width - TW) * 0.5,
          Btn.Rect.Top + (Btn.Rect.Height + 9) * 0.5,
          SmallFont, Paint);
      end;

      TPowderButtonKind.bkMortarGroup:
      begin
        { The mortar cap of the charge group - it carries the warm, ~18%
          brightened colour of the SELECTED charge so both visibly belong
          together, with a bright border while Mortar mode is the active
          mode. While the own ROCKET SILO is destroyed the button is LOCKED
          - greyed out with the status hint "SILO LOST" instead of the
          caption, and the click cannot arm the mortar mode (the pending
          mode is rejected by ApplyPendingGameActions). A Reset / new arena
          rebuilds the silo and re-enables it. }
        if not SiloOK then
        begin
          Paint.Style := TSkPaintStyle.Fill;
          Paint.Color := $FF161A22;   // dimmed "locked" card
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
          Paint.Color := $FF5A6270;   // dimmed hint text
          Txt := 'SILO LOST';
          TW := SmallFont.MeasureText(Txt);
          ACanvas.DrawSimpleText(Txt,
            Btn.Rect.Left + (Btn.Rect.Width - TW) * 0.5,
            Btn.Rect.Top + (Btn.Rect.Height + 9) * 0.5,
            SmallFont, Paint);
        end
        else
        begin
          Paint.Style := TSkPaintStyle.Fill;
          Paint.Color := ChargeBaseColor;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
          if (ModeL = sbmMortar) or (Btn.ID = HoverID) then
          begin
            Paint.Style := TSkPaintStyle.Stroke;
            Paint.StrokeWidth := 1.6;
            if ModeL = sbmMortar then
              Paint.Color := $FFE0E8F5   // active mortar mode: bright frame
            else
              Paint.Color := $A0FFFFFF;  // hover: soft white
            ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
          end;
          Paint.Style := TSkPaintStyle.Fill;
          Paint.Color := $FF10141C;      // dark text stays readable on it
          Txt := 'Mortar';
          TW := SmallFont.MeasureText(Txt);
          ACanvas.DrawSimpleText(Txt,
            Btn.Rect.Left + (Btn.Rect.Width - TW) * 0.5,
            Btn.Rect.Top + (Btn.Rect.Height + 9) * 0.5,
            SmallFont, Paint);
        end;
      end;

      TPowderButtonKind.bkControl:
      begin
        { "Control" - takes over the selected unit (hotkey F). Highlighted while a
          unit is directly controlled. }
        Paint.Style := TSkPaintStyle.Fill;
        if FGame.ControlledUnitIdx >= 0 then
        begin
          Paint.Color := $FF26334A;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
          Paint.Style := TSkPaintStyle.Stroke;
          Paint.StrokeWidth := 1.5;
          Paint.Color := $FFE0E8F5;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
        end
        else
        begin
          Paint.Color := $FF232C3C;
          ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
          if Btn.ID = HoverID then
          begin
            Paint.Style := TSkPaintStyle.Stroke;
            Paint.StrokeWidth := 1.5;
            Paint.Color := $A0FFFFFF;
            ACanvas.DrawRoundRect(Btn.Rect, 4, 4, Paint);
          end;
        end;
        Paint.Style := TSkPaintStyle.Fill;
        Paint.Color := $FFE6ECF5;
        Txt := 'Control (F)';
        TW := SmallFont.MeasureText(Txt);
        ACanvas.DrawSimpleText(Txt,
          Btn.Rect.Left + (Btn.Rect.Width - TW) * 0.5,
          Btn.Rect.Top + (Btn.Rect.Height + 9) * 0.5,
          SmallFont, Paint);
      end;
    end;
  end;

  // Brush label centered between - and +
  if (BrushMinusRect.Width > 0) and (BrushPlusRect.Width > 0) then
  begin
    Txt := Format('Brush: %d', [BR]);
    TW := MatFont.MeasureText(Txt);
    Paint.Style := TSkPaintStyle.Fill;
    Paint.Color := TAlphaColors.White;
    ACanvas.DrawSimpleText(Txt,
      BrushMinusRect.Right + (BrushPlusRect.Left - BrushMinusRect.Right - TW) * 0.5,
      BrushMinusRect.Top + (BrushMinusRect.Height + 11) * 0.5,
      MatFont, Paint);
  end;
end;

{ =============================================================================
  RENDER EFFECT (worker thread)
============================================================================= }

procedure TSkiaCatlingCommando3D.RenderEffect(const ACanvas: ISkCanvas; const ADest: TRectF; const ATime: Double);
var
  ViewW, ViewH, SimW, SimH: Integer;
  ImgInfo: TSkImageInfo;
  GPUImg: ISkImage;
  Typeface: ISkTypeface;
  Font: ISkFont;
  Paint: ISkPaint;
  Delta: Double;
  Ticks: Integer;
begin
  ViewW := Round(ADest.Width);
  ViewH := Round(ADest.Height);
  if (ViewW <= 0) or (ViewH <= 0) then
    Exit;
  if not Active then
  begin
    inherited RenderEffect(ACanvas, ADest, ATime);
    Exit;
  end;
  if not InitOffscreenGL then
  begin
    // GL 4.3 not available: draw the error instead of a black box
    ACanvas.Clear($FF1A0000);
    Typeface := TSkTypeface.MakeDefault;
    Font := TSkFont.Create(Typeface, 16);
    Paint := TSkPaint.Create;
    Paint.Color := TAlphaColors.White;
    ACanvas.DrawSimpleText('GL 4.3 Error: ' + FErrorMsg, 20, 40, Font, Paint);
    Exit;
  end;

  // Automatic half-resolution simulation scaling for large windows
  if (ViewW > 1100) or (ViewH > 750) then
  begin
    SimW := ViewW div 2;
    SimH := ViewH div 2;
  end
  else
  begin
    SimW := ViewW;
    SimH := ViewH;
  end;

  FViewW := ViewW;
  FViewH := ViewH;

  // ---- Fixed-tick accumulator: the cell simulation runs at TICK_HZ, the
  // camera/render rate stays free. Falling behind drops the backlog instead
  // of spiralling into catch-up ticks.
  if FLastFrameTime <= 0 then
    FLastFrameTime := ATime;
  Delta := ATime - FLastFrameTime;
  FLastFrameTime := ATime;
  if Delta < 0 then
    Delta := 0;
  if Delta > 0.5 then
    Delta := 0.5;
  FTickAccum := FTickAccum + Delta;
  Ticks := 0;
  while (FTickAccum >= TICK_INTERVAL) and (Ticks < MAX_TICKS_PER_FRAME) do
  begin
    RunSimulationTick(ATime);
    FTickAccum := FTickAccum - TICK_INTERVAL;
    Inc(Ticks);
  end;
  if Ticks = MAX_TICKS_PER_FRAME then
    FTickAccum := 0;

  RenderFrame(ATime, ViewW, ViewH, SimW, SimH);

  // Compute-thread FPS measurement (like uSkiaGPULiquid)
  if FGPULastTime <= 0 then
    FGPULastTime := ATime;
  Inc(FGPUFrameCount);
  if (ATime - FGPULastTime) >= 1.0 then
  begin
    FGPURealFPS := Round(FGPUFrameCount / (ATime - FGPULastTime));
    FGPUFrameCount := 0;
    FGPULastTime := ATime;
  end;

  // Composite the raymarched frame (zero-copy raster wrap, BGRA8888)
  ACanvas.Clear(TAlphaColors.Black);
  ImgInfo := TSkImageInfo.Create(SimW, SimH, TSkColorType.BGRA8888, TSkAlphaType.Premul);
  GPUImg := TSkImage.MakeFromRaster(ImgInfo, Pointer(FPixelBuffer), SimW * 4);
  if Assigned(GPUImg) then
    ACanvas.DrawImageRect(GPUImg, RectF(0, 0, SimW, SimH), RectF(0, 0, ViewW, ViewH), TSkSamplingOptions.Medium);

  // Built-in Skia HUD: material toolbar, brush + info panel
  DrawHUD(ACanvas, ViewW, ViewH);
  // Sandbox battle overlay: minimap, selection, units, cockpit + radar
  DrawGameOverlay(ACanvas, ViewW, ViewH);
end;

{ =============================================================================
  MOUSE INPUT (main thread; shared state is guarded by FParamLock)
============================================================================= }

procedure TSkiaCatlingCommando3D.MouseDown(Button: TMouseButton; Shift: TShiftState; X, Y: Single);
var
  ID: Integer;
  TB: TPowderToolbar;
  InfoRect: TRectF;
  Side: Boolean;
  OverUI, ShouldFocus: Boolean;
  MM: TRectF;
  ModeL: TSandboxMode;
  MX, MZ: Integer;
begin
  inherited;
  ShouldFocus := False;
  FParamLock.Acquire;
  try
    FMousePos := PointF(X, Y);
    ModeL := FMode;
    if Button = TMouseButton.mbLeft then
    begin
      Side := FSidebarRight;
      TB := ComputeToolbar(Width, Height);
      InfoRect := ComputeInfoRect(Width, Height, Side);
      if ModeL = sbmHeli then
        MM := RectF(0, 0, 0, 0)
      else
        MM := MinimapRect(Width, Height);
      if FWorldComboOpen then
      begin
        ID := HitTestWorldCombo(X, Y, Width, Height, -1);
        if ID <> -1 then
        begin
          ToolbarClicked(ID);
          Exit;
        end;
      end;

      OverUI := TB.BarRect.Contains(PointF(X, Y)) or InfoRect.Contains(PointF(X, Y))
        or ((MM.Width > 0) and MM.Contains(PointF(X, Y)));
      if OverUI then
      begin
        ID := HitTestToolbar(X, Y, Width, Height);
        // world size dropdown open? its rows are hit-tested FIRST
        if FWorldComboOpen then
          ID := HitTestWorldCombo(X, Y, Width, Height, ID);
        if ID >= 0 then
          ToolbarClicked(ID)
        else if (MM.Width > 0) and MM.Contains(PointF(X, Y)) then
        begin
          // Minimap click: move order for the selected units, or pan the
          // camera there when nothing is selected.
          MX := ClampI(Trunc((X - MM.Left) / MM.Width * FGridX), 0, FGridX - 1);
          MZ := ClampI(Trunc((Y - MM.Top) / MM.Height * FGridZ), 0, FGridZ - 1);
          if FSharedSelCount > 0 then
          begin
            FPendingMoveOrder := True;
            FPendingMoveX := MX;
            FPendingMoveZ := MZ;
          end
          else
          begin
            FTargetX := ClampF(FBoxMinX + (MX + 0.5) * VOXEL_WORLD, FBoxMinX + 0.05, FBoxMaxX - 0.05);
            FTargetZ := ClampF(FBoxMinZ + (MZ + 0.5) * VOXEL_WORLD, FBoxMinZ + 0.05, FBoxMaxZ - 0.05);
          end;
        end;
      end
      else
      begin
        // a DIRECTLY CONTROLLED unit consumes the buttons
        // first - LMB fires its weapon, and nothing selects / paints while
        // the chase camera is active. The flags are drained per tick by
        // ControlInputFromKeys.
        if FControlledActive then
        begin
          FPendingControlFire := True;
          ShouldFocus := True;
        end
        else
        case ModeL of
          sbmBuild, sbmOnlyBuild:
          begin
            if FSelectTool or (ssShift in Shift) then
            begin
              // Select tool armed (or Shift held): LMB drag = RTS box select.
              // A short click is resolved by the worker via the 3D pick
              // (own unit -> select, ground -> A* move, enemy unit / base ->
              // attack) - no material is ever painted while armed.
              FSelectDrag := True;
              FSelectMoved := 0;
              FSelectX0 := X;
              FSelectY0 := Y;
              FSelectX1 := X;
              FSelectY1 := Y;
              ShouldFocus := True;
            end
            else
            begin
              FPainting := True;
              ShouldFocus := True;
            end;
          end;
          sbmMortar:
          begin
            // while the Shoot/Sand/Blast mortar mode is armed, a
            // plain left click on the play field FIRES the selected charge
            // at the crosshair - independently of the Select tool state,
            // never swallowed by the selection logic above.
            FPendingMortar := True;
            ShouldFocus := True;
          end;
          sbmHeli:
          begin
            FPendingRocket := True;
            ShouldFocus := True;
          end;
          sbmDig:
          begin
            { DIG TOOL - the press captures the current 3D pick as the START point
              (the worker publishes it every frame into FSharedPick*); the
              release in MouseUp decides through the 3D distance between
              start and end whether this was a short click (hide hole,
              dist < 3.0) or a drag (tunnel order, dist >= 3.0). The cyan
              preview line is drawn by the worker overlay while FDigDragUI
              is held. }
            FDigDragUI := True;
            FDigStartMode := FSharedPickMode;
            FDigStartPX := FSharedPickX;
            FDigStartPY := FSharedPickY;
            FDigStartPZ := FSharedPickZ;
            FDigStartGX := FSharedPickGX;
            FDigStartGZ := FSharedPickGZ;
            ShouldFocus := True;
          end;
        end;
      end;
    end
    else if (Button = TMouseButton.mbRight) or (Button = TMouseButton.mbMiddle) then
    begin
      // RMB of a directly controlled catling = DIG (the
      // 1:1 shovel). Any other unit keeps the orbit / order behaviour.
      if FControlledActive then
      begin
        FPendingControlDig := True;
      end
      else
      begin
        FOrbiting := True;
        FOrbitLast := PointF(X, Y);
        FOrbitMoved := 0;
      end;
    end;
  finally
    FParamLock.Release;
  end;
  if ShouldFocus then
    SetFocus;
end;

procedure TSkiaCatlingCommando3D.MouseMove(Shift: TShiftState; X, Y: Single);
var
  D: TPointF;
  TB: TPowderToolbar;
  InfoRect: TRectF;
  Side: Boolean;
begin
  inherited;
  FParamLock.Acquire;
  try
    FMousePos := PointF(X, Y);
    if FSelectDrag then
    begin
      // live rubber band of the box select + accumulated drag distance
      // (distinguishes a short click from a box drag on MouseUp)
      FSelectMoved := FSelectMoved + Abs(X - FSelectX1) + Abs(Y - FSelectY1);
      FSelectX1 := X;
      FSelectY1 := Y;
    end;
    if FOrbiting and (FMode <> sbmHeli) then
    begin
      D := PointF(X - FOrbitLast.X, Y - FOrbitLast.Y);
      FOrbitMoved := FOrbitMoved + Abs(D.X) + Abs(D.Y);
      FOrbitLast := PointF(X, Y);
      FYaw := FYaw + D.X * 0.008;
      FPitch := ClampF(FPitch + D.Y * 0.008, -1.50, 1.50);
    end;
    // Moving over UI stops painting immediately (drag out of viewport)
    if FPainting then
    begin
      Side := FSidebarRight;
      TB := ComputeToolbar(Width, Height);
      InfoRect := ComputeInfoRect(Width, Height, Side);
      if TB.BarRect.Contains(PointF(X, Y)) or InfoRect.Contains(PointF(X, Y)) then
        FPainting := False;
    end;
  finally
    FParamLock.Release;
  end;
end;

procedure TSkiaCatlingCommando3D.MouseUp(Button: TMouseButton; Shift: TShiftState; X, Y: Single);
begin
  inherited;
  FParamLock.Acquire;
  try
    FMousePos := PointF(X, Y);
    if Button = TMouseButton.mbLeft then
    begin
      FPainting := False;
      // Box select keeps the units marked; the worker applied the rectangle
      // to the unit set continuously while the band was live.
      if FSelectDrag then
      begin
        FSelectDrag := False;
        // short click (almost no drag) = direct order of the Select tool,
        // resolved against the current 3D pick by the worker thread
        if FSelectMoved < 6 then
          FPendingSelectClick := True;
      end;
      { DIG TOOL release - the worker resolves the pressed start point
        (FDigStart*) + its own current pick into a hide hole (short click)
        or a tunnel order (drag). }
      if FDigDragUI then
      begin
        FDigDragUI := False;
        FPendingDigRelease := True;
      end;
    end
    else if (Button = TMouseButton.mbRight) or (Button = TMouseButton.mbMiddle) then
    begin
      // Right CLICK (no orbit drag) = quick order for the selected units:
      // move to the ground pick, or attack when the pick is an enemy unit /
      // inside the enemy base zone (the worker resolves the 3D pick).
      if (FMode in [sbmBuild, sbmOnlyBuild]) and (FOrbitMoved < 6) then
      begin
        FPendingMoveOrder := True;
        FPendingMoveX := -1; // use the current 3D pick
        FPendingMoveZ := -1;
      end;
      { In the DIG TOOL mode a right CLICK (no orbit drag) CANCELS the
        highlighted target mode back to Build/RTS without issuing an
        order. }
      if (FMode = sbmDig) and (FOrbitMoved < 6) then
      begin
        FPendingGameMode := 0;   // back to sbmBuild
        FDigDragUI := False;
        FPendingDigRelease := False;
      end;
      FOrbiting := False;
    end;
  finally
    FParamLock.Release;
  end;
end;

procedure TSkiaCatlingCommando3D.MouseWheel(Shift: TShiftState; WheelDelta: Integer; var Handled: Boolean);
begin
  FParamLock.Acquire;
  try
    // While the world size dropdown is open the wheel scrolls its list
    // instead of zooming the camera.
    if FWorldComboOpen then
    begin
      if WheelDelta > 0 then
        FWorldComboScroll := FWorldComboScroll - 1
      else if WheelDelta < 0 then
        FWorldComboScroll := FWorldComboScroll + 1;
      if FWorldComboScroll < 0 then
        FWorldComboScroll := 0;
      if FWorldComboScroll > WORLD_PRESET_COUNT - WORLD_COMBO_ROWS then
        FWorldComboScroll := WORLD_PRESET_COUNT - WORLD_COMBO_ROWS;
      Handled := True;
      Exit;
    end;
    // Sign-based zoom: robust against different wheel-delta magnitudes.
    // The upper bound covers the huge 2048-wide worlds (box ~25 units wide).
    // The lower limit (~9.6 voxels above the target) lets the camera dive
    // right down to the catlings.
    if WheelDelta > 0 then
      FDist := ClampF(FDist / 1.12, 0.12, 14.0)
    else if WheelDelta < 0 then
      FDist := ClampF(FDist * 1.12, 0.12, 14.0);
  finally
    FParamLock.Release;
  end;
  Handled := True;
end;

{ -----------------------------------------------------------------------------
  KEYBOARD (main thread; state guarded by FParamLock)

  Build / Mortar mode: WASD / arrows pan the camera target, Q/E change the
  look-at height, Home resets the view. Heli mode: the same keys fly the
  helicopter directly (SkiaVoxelComanche controls: W/S thrust, A/D turn,
  Q/E altitude, P/O throttle, R / Space rockets). F1..F3 switch the game
  mode, ESC clears the unit selection. KeyDown auto-repeats while held.
----------------------------------------------------------------------------- }
procedure TSkiaCatlingCommando3D.KeyDown(var Key: Word; var KeyChar: Char; Shift: TShiftState);
var
  FwdX, FwdZ, RgtX, RgtZ, Step: Single;
  Handled: Boolean;
  ModeL: TSandboxMode;
  VK: Word;
begin
  Step := 0.09;
  Handled := False;
  // WASD reliability: FMX often delivers letter keys with Key = 0 and the
  // real key ONLY in KeyChar (UpCase(KeyChar) = 'W' etc.). Map the char onto
  // the matching virtual-key slot FIRST so both FKeys and the camera switch
  // see a real vk code; the arrow keys keep their native vk codes.
  VK := Key;
  case UpCase(KeyChar) of
    'W': VK := vkW;
    'A': VK := vkA;
    'S': VK := vkS;
    'D': VK := vkD;
    'Q': VK := vkQ;
    'E': VK := vkE;
    'P': VK := vkP;
    'O': VK := vkO;
    'R': VK := vkR;
    'F': VK := vkF;   // take over / release the selected unit
    'V': VK := vkV;   // catling vomit / special of the direct mode
  end;
  if VK = 0 then
    VK := Key;
  FParamLock.Acquire;
  try
    if VK <= 255 then
      FKeys[VK] := True;
    ModeL := FMode;
    // F toggles the direct control of the selected unit;
    // the worker applies the takeover / release on the next tick.
    if VK = vkF then
    begin
      FPendingControlToggle := True;
      Handled := True;
    end
    else if (VK = vkA) and (ssCtrl in Shift) then
    begin
      // Ctrl+A = Select All - tanks, catlings AND helis of
      // the player side share one selection (identical orders for all).
      FGame.SelectAllOwn;
      Handled := True;
    end
    else if Key = vkF1 then
    begin
      FPendingGameMode := 0;
      Handled := True;
    end
    else if Key = vkF2 then
    begin
      FPendingGameMode := 1;
      Handled := True;
    end
    else if Key = vkF3 then
    begin
      FPendingGameMode := 2;
      Handled := True;
    end
    else if Key = vkF4 then
    begin
      FPendingGameMode := 3; // Only Build
      Handled := True;
    end
    else if Key = vkEscape then
    begin
      FPendingDeselect := True;
      // Esc leaves the direct control first (the selection stays)
      if FControlledActive then
        FPendingControlToggle := True;
      // Esc also leaves the dig tool target mode (no order)
      if ModeL = sbmDig then
      begin
        FPendingGameMode := 0;   // back to sbmBuild
        FDigDragUI := False;
        FPendingDigRelease := False;
      end;
      Handled := True;
    end
    else if FControlledActive then
    begin
      // the DIRECTLY CONTROLLED unit consumes the movement
      // keys - the RTS camera stays put while the catling walks / the tank
      // drives / the heli flies (the worker reads FKeys every tick).
      case VK of
        vkW, vkUp, vkS, vkDown, vkA, vkLeft, vkD, vkRight, vkQ, vkE,
        vkSpace, vkV:
          Handled := True;
      end;
    end
    else if ModeL = sbmHeli then
    begin
      // The heli consumes the movement keys (worker reads FKeys each tick);
      // the KeyChar mapping above feeds exactly those slots.
      case VK of
        vkW, vkUp, vkS, vkDown, vkA, vkLeft, vkD, vkRight, vkQ, vkE, vkR, vkSpace:
          Handled := True;
      end;
    end
    else
    begin
      // Camera looks toward (-Sin(yaw), -Cos(yaw)) in the world XZ plane.
      // Camera right vector is (Cos(yaw), -Sin(yaw)).
      // -> W/Up moves the target forward (into the scene), S/Down moves it
      //    backward, A/Left strafes left, D/Right strafes right.
      FwdX := -Sin(FYaw);
      FwdZ := -Cos(FYaw);
      RgtX := Cos(FYaw);
      RgtZ := -Sin(FYaw);
      case VK of
        vkW, vkUp:
        begin
          FTargetX := FTargetX + FwdX * Step;
          FTargetZ := FTargetZ + FwdZ * Step;
          Handled := True;
        end;
        vkS, vkDown:
        begin
          FTargetX := FTargetX - FwdX * Step;
          FTargetZ := FTargetZ - FwdZ * Step;
          Handled := True;
        end;
        vkA, vkLeft:
        begin
          FTargetX := FTargetX - RgtX * Step;
          FTargetZ := FTargetZ - RgtZ * Step;
          Handled := True;
        end;
        vkD, vkRight:
        begin
          FTargetX := FTargetX + RgtX * Step;
          FTargetZ := FTargetZ + RgtZ * Step;
          Handled := True;
        end;
        vkQ:
        begin
          FTargetY := ClampF(FTargetY - Step, FBoxMinY + 0.05, FBoxMaxY - 0.05);
          Handled := True;
        end;
        vkE:
        begin
          FTargetY := ClampF(FTargetY + Step, FBoxMinY + 0.05, FBoxMaxY - 0.05);
          Handled := True;
        end;
        vkHome:
        begin
          FTargetX := 0;
          FTargetY := 0;
          FTargetZ := 0;
          FYaw := -0.62;
          FPitch := 0.42;
          FDist := 2.75;
          Handled := True;
        end;
      end;
      if Handled then
      begin
        FTargetX := ClampF(FTargetX, FBoxMinX + 0.05, FBoxMaxX - 0.05);
        FTargetZ := ClampF(FTargetZ, FBoxMinZ + 0.05, FBoxMaxZ - 0.05);
      end;
    end;
  finally
    FParamLock.Release;
  end;
  if Handled then
    Key := 0
  else
    inherited;
end;

procedure TSkiaCatlingCommando3D.KeyUp(var Key: Word; var KeyChar: Char; Shift: TShiftState);
var
  VK: Word;
begin
  inherited;
  // Same KeyChar -> vk slot mapping as KeyDown, so a key released with
  // Key = 0 really clears the FKeys slot it was pressed into.
  VK := Key;
  case UpCase(KeyChar) of
    'W': VK := vkW;
    'A': VK := vkA;
    'S': VK := vkS;
    'D': VK := vkD;
    'Q': VK := vkQ;
    'E': VK := vkE;
    'P': VK := vkP;
    'O': VK := vkO;
    'R': VK := vkR;
    'F': VK := vkF;
    'V': VK := vkV;
  end;
  if VK = 0 then
    VK := Key;
  FParamLock.Acquire;
  try
    if VK <= 255 then
      FKeys[VK] := False;
  finally
    FParamLock.Release;
  end;
end;

{ =============================================================================
  SANDBOX BATTLE (worker thread)
============================================================================= }

{ -----------------------------------------------------------------------------
  Pending UI intents: swap the shared flags under the lock, then apply them
  with the worker-owned pick/camera state. The pick resolution for orders
  is shared by the Select tool clicks and the quick right-click commands.
----------------------------------------------------------------------------- }
procedure TSkiaCatlingCommando3D.ApplyPendingGameActions;
var
  WorldSize, GameMode, SpawnUnit, MortarCharge: Integer;
  MoveOrder, Mortar, Deselect, SelectClick: Boolean;
  DigRelease: Boolean;              // dig tool release
  MoveX, MoveZ: Integer;
  SX, SZ: Integer;
  ClickUnit: TSbxUnit;
  { Resolved dig start / end voxel points }
  DSX, DSY, DSZ, DEX, DEY, DEZ: Integer;
  DValid: Boolean;

  { Resolves the current 3D pick into a unit order: clicking an enemy unit
    (or the enemy base zone) becomes an attack order, anything else is a
    plain A* move. Returns True when an order was issued. }
  function ResolvePickOrder: Boolean;
  var
    U: TSbxUnit;
    OX, OZ: Integer;
  begin
    Result := False;
    if FPickMode = 1 then
    begin
      // exact voxel hit: an enemy armor voxel = attack THIS unit
      U := FGame.UnitAt(FPickX, FPickY, FPickZ);
      if (U <> nil) and U.IsEnemy then
      begin
        FGame.OrderSelectedAttackUnit(U);
        Exit(True);
      end;
      OX := FPickX;
      OZ := FPickZ;
    end
    else if FPickMode = 2 then
    begin
      OX := FPickGX;
      OZ := FPickGZ;
    end
    else
      Exit;
    if FGame.InEnemyBase(OX, OZ) then
    begin
      // ground inside the enemy base zone: attack-move towards the base
      FGame.OrderSelectedAttackPoint(OX, OZ);
      Result := True;
    end
    else
    begin
      FGame.OrderSelected(OX, OZ);
      Result := True;
    end;
  end;

begin
  FParamLock.Acquire;
  try
    WorldSize := FPendingWorldSize;
    GameMode := FPendingGameMode;
    SpawnUnit := FPendingSpawnUnit;
    MoveOrder := FPendingMoveOrder;
    MoveX := FPendingMoveX;
    MoveZ := FPendingMoveZ;
    Mortar := FPendingMortar;
    Deselect := FPendingDeselect;
    SelectClick := FPendingSelectClick;
    MortarCharge := FPendingMortarCharge;
    DigRelease := FPendingDigRelease;
    FPendingWorldSize := -1;
    FPendingGameMode := -1;
    FPendingSpawnUnit := 0;
    FPendingMoveOrder := False;
    FPendingMoveX := -1;
    FPendingMoveZ := -1;
    FPendingMortar := False;
    FPendingDeselect := False;
    FPendingSelectClick := False;
    FPendingMortarCharge := -1;
    FPendingDigRelease := False;
    if GameMode >= 0 then
    begin
      { MORTAR MODE LOCK - entering sbmMortar requires the own rocket silo to
        stand (SiloIntact). The button / F2 request is simply not applied
        while the silo is destroyed (the Mortar button is greyed out with
        the status hint "SILO LOST" - see DrawHUD). }
      if (TSandboxMode(GameMode) = sbmMortar) and (not FGame.SiloIntact(0)) then
        GameMode := -1;   // rejected - the current mode simply stays
      if GameMode >= 0 then
      begin
        FMode := TSandboxMode(GameMode);
        FPainting := False;
        // Only Build silences the enemy side completely (AI timers, enemy
        // spawns and all enemy fire); every other mode brings it back
        FGame.SetOnlyBuild(FMode = sbmOnlyBuild);
      end;
    end;
    { An ACTIVE mortar mode falls back to Build/RTS the moment the own silo is
      destroyed - neither F2 nor the Mortar button can re-arm it until the
      silo is rebuilt (Reset / new arena). }
    if (FMode = sbmMortar) and (not FGame.SiloIntact(0)) then
    begin
      FMode := sbmBuild;
      FPainting := False;
    end;
  finally
    FParamLock.Release;
  end;

  if WorldSize >= 0 then
    ApplyWorldSize(WorldSize);

  if MortarCharge >= 0 then
    FGame.MortarPayload := CHARGE_MATS[MortarCharge]; // 0 = real blast

  if Deselect then
    FGame.ClearSelection;

  if SpawnUnit <> 0 then
  begin
    { The tank ramp core does not gate "Tank +" - catlings, tanks and helis can
      be spawned freely at any time; the game layer caps the army at
      SBX_MAX_PLAYER_UNITS = 48. }
    // New ground units spawn on a FREE, OPEN
    // column IN FRONT of the own base exit - the game layer's
    // SpawnUnitAtBase runs a small spiral search around the requested spot
    // (skips walls, towers and other units) and rests the unit at
    // Y = HeightAt + 0.5. The cursor pick is honoured when it lies on the
    // player half, otherwise the base exit is used; helis always spawn
    // over the base centre at the real terrain height + 10.0.
    SX := -1;
    SZ := -1;
    if (FPickMode = 1) and (FPickX < FGridX div 2) then
    begin
      SX := FPickX;
      SZ := FPickZ;
    end
    else if (FPickMode = 2) and (FPickGX < FGridX div 2) then
    begin
      SX := FPickGX;
      SZ := FPickGZ;
    end;
    if SX < 0 then
    begin
      // in front of the own base exit (towards the battlefield centre)
      SX := Max(6, FGridX div 12) + 6;
      SZ := FGridZ div 2;
    end;
    SX := ClampI(SX, 2, FGridX - 3);
    SZ := ClampI(SZ, 2, FGridZ - 3);
    if FGame.PlayerUnitCount < SBX_MAX_PLAYER_UNITS then
    begin
      if SpawnUnit = 1 then
        FGame.SpawnUnitAtBase(sukTank, False, SX, SZ)
      else if SpawnUnit = 2 then
        FGame.SpawnUnitAtBase(sukSoldier, False, SX, SZ)
      else if SpawnUnit = 3 then
        // "Heli +" - a fresh player heli over the base
        FGame.SpawnHeliUnit(False, Max(6, FGridX div 12), FGridZ div 2);
    end;
  end;

  if MoveOrder then
  begin
    // quick right-click command: attack the picked enemy / base, else move
    if MoveX >= 0 then
      FGame.OrderSelected(MoveX, MoveZ)
    else
      ResolvePickOrder;
  end;

  if SelectClick then
  begin
    // short click of the Select/Shoot tool (no box was dragged)
    if FPickMode = 1 then
    begin
      // own unit -> select it directly; enemy unit -> attack order
      ClickUnit := FGame.UnitAt(FPickX, FPickY, FPickZ);
      if ClickUnit = nil then
        ResolvePickOrder // terrain hit: move / attack by position
      else if ClickUnit.IsEnemy then
        FGame.OrderSelectedAttackUnit(ClickUnit)
      else
        FGame.SelectSingle(ClickUnit);
    end
    else
      // ground (or miss): send the already selected units via A* / attack
      ResolvePickOrder;
  end;

  if Mortar and FGame.Ready then
  begin
    if FPickMode = 1 then
      FGame.FireMortar(FPickX, FPickY, FPickZ)
    else if FPickMode = 2 then
      FGame.FireMortar(FPickGX, 0, FPickGZ);
  end;

  { DIG TOOL release - the worker resolves the pressed START point (captured
    on MouseDown from the published pick) plus its own CURRENT pick into the
    END point. A 3D distance below 3.0 voxels is a short click -> HIDE HOLE
    order; anything larger is a drag -> TUNNEL order along the drawn line.
    Once an order is actually set the highlighted target mode returns to
    Build/RTS; a miss (no pick) keeps the mode armed for the next try. }
  if DigRelease and FGame.Ready then
  begin
    DValid := False;
    FParamLock.Acquire;
    try
      // resolve the captured start point into voxel coordinates
      if FDigStartMode = 1 then
      begin
        DSX := FDigStartPX;
        DSY := FDigStartPY;
        DSZ := FDigStartPZ;
        DValid := True;
      end
      else if FDigStartMode = 2 then
      begin
        DSX := FDigStartGX;
        DSZ := FDigStartGZ;
        DSY := FGame.TerrainY(DSX, DSZ);
        DValid := True;
      end;
    finally
      FParamLock.Release;
    end;
    if DValid then
    begin
      // resolve the CURRENT worker pick into the end point
      if FPickMode = 1 then
      begin
        DEX := FPickX;
        DEY := FPickY;
        DEZ := FPickZ;
      end
      else if FPickMode = 2 then
      begin
        DEX := FPickGX;
        DEZ := FPickGZ;
        DEY := FGame.TerrainY(DEX, DEZ);
      end
      else
        DValid := False;
    end;
    if DValid then
    begin
      if Sqrt(Sqr(DEX - DSX) + Sqr(DEY - DSY) + Sqr(DEZ - DSZ)) < 3.0 then
        // short click: hide hole at the start point
        FGame.OrderSelectedDigHole(DSX, DSY, DSZ)
      else
        // drag: tunnel from the start to the end point
        FGame.OrderSelectedDigTunnel(DSX, DSY, DSZ, DEX, DEY, DEZ);
      { order set -> the dig tool mode ends (button un-highlights, the
        next left click selects / paints again) }
      FPendingGameMode := 0;   // sbmBuild
    end;
  end;
end;

{ -----------------------------------------------------------------------------
  World size switch: the voxel / plan / claim SSBOs are DELETED and recreated
  for the new active size (Int64/NativeInt byte sizes - a 2048x48x2048 preset
  needs ~786 MB per voxel buffer, which still fits 64-bit size types but must
  never be multiplied through 32-bit intermediates), the R8UI textures and the
  ping-pong PBO heightmap/surface readback are rebuilt for the active region,
  and a fresh battle starts on the rebuilt arena (with a NEW random terrain
  variant).
  OOM safety: when one of the four SSBO allocations fails (driver limit /
  exhausted VRAM), the previous preset is fully restored instead of leaving
  half-allocated buffers behind - the whole method simply re-runs for the
  previous preset and the caller (ApplyPendingGameActions) sees the
  previous world again.
----------------------------------------------------------------------------- }
procedure TSkiaCatlingCommando3D.ApplyWorldSize(APreset: Integer);
var
  I, OldPreset, NewX, NewY, NewZ: Integer;
  ZeroVal, ClaimVal: Cardinal;
  NeedBytes, MaxSSBO: Int64;
  Ok: Boolean;
begin
  OldPreset := FGridPreset;
  if (APreset < 0) or (APreset >= WORLD_PRESET_COUNT) then
    Exit;
  NewX := WORLD_PRESETS[APreset][0];
  NewY := WORLD_PRESETS[APreset][1];
  NewZ := WORLD_PRESETS[APreset][2];
  NeedBytes := Int64(NewX) * NewY * NewZ * 4;
  if Assigned(glGetInteger64v) then
  begin
    MaxSSBO := 0;
    glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, @MaxSSBO);
    if (MaxSSBO > 0) and (NeedBytes > MaxSSBO) then
      Exit;
  end;

  FParamLock.Acquire;
  try
    FGridPreset := APreset;
    FGridX := NewX;
    FGridY := NewY;
    FGridZ := NewZ;
  finally
    FParamLock.Release;
  end;
  FWorkX := FGridX div 4;
  FWorkY := FGridY div 4;
  FWorkZ := FGridZ div 4;
  FBoxMinX := -FGridX * 0.5 * VOXEL_WORLD;
  FBoxMinY := -FGridY * 0.5 * VOXEL_WORLD;
  FBoxMinZ := -FGridZ * 0.5 * VOXEL_WORLD;
  FBoxMaxX := FGridX * 0.5 * VOXEL_WORLD;
  FBoxMaxY := FGridY * 0.5 * VOXEL_WORLD;
  FBoxMaxZ := FGridZ * 0.5 * VOXEL_WORLD;

  if FVoxels[0] <> 0 then
    glDeleteBuffers(1, @FVoxels[0]);
  if FVoxels[1] <> 0 then
    glDeleteBuffers(1, @FVoxels[1]);
  if FPlanBuf <> 0 then
    glDeleteBuffers(1, @FPlanBuf);
  if FClaimBuf <> 0 then
    glDeleteBuffers(1, @FClaimBuf);
  FVoxels[0] := 0;
  FVoxels[1] := 0;
  FPlanBuf := 0;
  FClaimBuf := 0;
  ZeroVal := 0;
  ClaimVal := CLAIM_NONE_VALUE;
  Ok := True;
  Ok := Ok and CreateZeroSSBO(FVoxels[0], NativeInt(NeedBytes), ZeroVal);
  Ok := Ok and CreateZeroSSBO(FVoxels[1], NativeInt(NeedBytes), ZeroVal);
  Ok := Ok and CreateZeroSSBO(FPlanBuf, NativeInt(NeedBytes), ZeroVal);
  Ok := Ok and CreateZeroSSBO(FClaimBuf, NativeInt(NeedBytes), ClaimVal);
  if not Ok then
  begin
    if OldPreset <> APreset then
      ApplyWorldSize(OldPreset)
    else
      ApplyWorldSize(DEFAULT_GRID_PRESET);
    Exit;
  end;
  FGridIndex := 0;
  FBlastIndex := 0;

  if FHeightTex <> 0 then
    glDeleteTextures(1, @FHeightTex);
  if FSurfaceTex <> 0 then
    glDeleteTextures(1, @FSurfaceTex);
  if FOccTex <> 0 then
    glDeleteTextures(1, @FOccTex);
  FHeightTex := 0;
  FSurfaceTex := 0;
  FOccTex := 0;
  glGenTextures(1, @FHeightTex);
  glBindTexture(GL_TEXTURE_2D, FHeightTex);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_R8UI, FGridX, FGridZ);
  glBindTexture(GL_TEXTURE_2D, 0);
  glGenTextures(1, @FSurfaceTex);
  glBindTexture(GL_TEXTURE_2D, FSurfaceTex);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_R8UI, FGridX, FGridZ);
  glBindTexture(GL_TEXTURE_2D, 0);
  glGenTextures(1, @FOccTex);
  glBindTexture(GL_TEXTURE_3D, FOccTex);
  glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTexStorage3D(GL_TEXTURE_3D, 1, GL_R8UI, FGridX div 8, FGridY div 8, FGridZ div 8);
  glBindTexture(GL_TEXTURE_3D, 0);

  for I := 0 to 1 do
    if FHeightPBOs[I] <> 0 then
      glDeleteBuffers(1, @FHeightPBOs[I]);
  for I := 0 to 1 do
    if FSurfPBOs[I] <> 0 then
      glDeleteBuffers(1, @FSurfPBOs[I]);
  glGenBuffers(2, @FHeightPBOs[0]);
  for I := 0 to 1 do
  begin
    glBindBuffer(GL_PIXEL_PACK_BUFFER, FHeightPBOs[I]);
    glBufferData(GL_PIXEL_PACK_BUFFER, NativeInt(Int64(FGridX) * FGridZ), nil, GL_STREAM_READ);
  end;
  glGenBuffers(2, @FSurfPBOs[0]);
  for I := 0 to 1 do
  begin
    glBindBuffer(GL_PIXEL_PACK_BUFFER, FSurfPBOs[I]);
    glBufferData(GL_PIXEL_PACK_BUFFER, NativeInt(Int64(FGridX) * FGridZ), nil, GL_STREAM_READ);
  end;
  glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
  FHeightPBOIndex := 0;
  FSurfPBOIndex := 0;
  FHeightHasData := False;
  FSurfHasData := False;
  FHeightValid := False;
  SetLength(FHeightMap, FGridX * FGridZ);
  if Length(FHeightMap) > 0 then
    FillChar(FHeightMap[0], Length(FHeightMap), 0);
  SetLength(FSurfaceMap, FGridX * FGridZ);
  if Length(FSurfaceMap) > 0 then
    FillChar(FSurfaceMap[0], Length(FSurfaceMap), 0);
  FMinimapImage := nil;
  FMinimapDirty := True;

  FArenaSeed := ArenaRandom(1000);
  FGame.SetWorld(FGridX, FGridY, FGridZ);
  FParamLock.Acquire;
  try
    FPendingPreset := 1 + Ord(TPowder3DPreset.pdArena);
  finally
    FParamLock.Release;
  end;
end;

{ Appends the AI wall requests as box stamp commands. }
procedure TSkiaCatlingCommando3D.BuildGameCommands;
var
  I: Integer;
  W: TSBXWall;
  D: TSBXDugCell;
begin
  for I := 0 to FGame.WallCount - 1 do
  begin
    W := FGame.Walls[I];
    AddBoxCmd(W.X0, W.X1, W.Y0, W.Y1, W.Z0, W.Z1, TMaterialType.mtWall);
  end;
  { The 1:1 catling dig steps free exactly the dug cells - each becomes one
    precise 1x1x1 air box command, so the mass the game layer deposited
    behind the digger is the ONLY matter in the system. }
  for I := 0 to FGame.DugCellCount - 1 do
  begin
    D := FGame.DugCells[I];
    AddBoxCmd(D.X, D.X, D.Y, D.Y, D.Z, D.Z, TMaterialType.mtEmpty);
  end;
end;

{ Uploads the CPU blast queue + the unit voxel stamps into their SSBOs
  (full list, once per simulation tick).
  CpuBlast layout: [0] = count, then voxelIdx, radius*4, force triples.
  Stamp layout: [0] = clear count, [1] = write count, then records of
  x, y, z, sfield - see SRC_UNITS for the sfield bit encoding. }
procedure TSkiaCatlingCommando3D.UploadGameBuffers;
var
  I, Cnt: Integer;
  B: TSBXBlast;
  CCnt, WCnt: Integer;
begin
  Cnt := FGame.BlastCount;
  if Cnt > MAX_CPU_BLASTS then
    Cnt := MAX_CPU_BLASTS;
  FCpuBlastData[0] := Cardinal(Cnt);
  for I := 0 to Cnt - 1 do
  begin
    B := FGame.Blasts[I];
    FCpuBlastData[1 + I * 3] := Cardinal(B.VX + FGridX * (B.VY + FGridY * B.VZ));
    FCpuBlastData[2 + I * 3] := Cardinal(Round(B.Radius * 4));
    FCpuBlastData[3 + I * 3] := Cardinal(B.Force);
  end;
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, FCpuBlastBuf);
  glBufferData(GL_SHADER_STORAGE_BUFFER, NativeInt((1 + Cnt * 3) * 4), @FCpuBlastData[0], GL_DYNAMIC_COPY);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

  // full stamp list: team debris cubes + wreck debris +
  // payload balls + debris clears (living units stamp no armor)
  UploadStamps(False, CCnt, WCnt);
end;

{ Packs one stamp record into the uint the shader decodes (bit layout in
  SRC_UNITS: mat | vel << 13 | payload << 20 | cluster id << 21 |
  debris-clear << 26). }
function EncodeStampField(const S: TSBXStamp): Cardinal;
begin
  Result := Cardinal(S.Mat and 31) or (Cardinal(S.Vel and 127) shl 13);
  if S.Payload then
    Result := Result or Cardinal(1 shl 20);
  if (S.ClusterID >= 1) and (S.ClusterID <= SBX_CLUSTER_MAX) then
    Result := Result or (Cardinal(S.ClusterID) shl 21);
  if S.DebrisClear then
    Result := Result or Cardinal(1 shl 26);
end;

{ Copies the game layer's stamp lists into the SSBO upload array and
  uploads them. Living units stamp no armor voxels, so the one remaining
  armor records are the one-shot debris cubes of KillUnit, applied exactly
  once per tick like the wreck debris, payload balls and debris clears.
  The ArmorOnly parameter stays False so the call sites remain stable; True
  would be a no-op misuse. }
function TSkiaCatlingCommando3D.UploadStamps(ArmorOnly: Boolean;
  out ClearCnt, WriteCnt: Integer): Boolean;
var
  I, Cnt, Total: Integer;
  S: TSBXStamp;
begin
  ClearCnt := 0;
  WriteCnt := 0;
  Total := 0;
  if ArmorOnly then
  begin
    { No persistent armor exists - nothing to restamp. }
    Result := False;
    Exit;
  end;

  // ---- clear records (armor clears first, then debris clears) ------------
  Cnt := FGame.StampClearCount;
  for I := 0 to Cnt - 1 do
  begin
    if Total >= MAX_UNIT_STAMPS then
      Break;
    S := FGame.StampClears[I];
    FStampData[2 + ClearCnt * 4] := Cardinal(S.X);
    FStampData[3 + ClearCnt * 4] := Cardinal(S.Y);
    FStampData[4 + ClearCnt * 4] := Cardinal(S.Z);
    FStampData[5 + ClearCnt * 4] := EncodeStampField(S);
    Inc(ClearCnt);
    Inc(Total);
  end;

  // ---- write records (debris armor cubes, wreck debris, payload balls) ----
  Cnt := FGame.StampWriteCount;
  for I := 0 to Cnt - 1 do
  begin
    if Total >= MAX_UNIT_STAMPS then
      Break;
    S := FGame.StampWrites[I];
    FStampData[2 + (ClearCnt + WriteCnt) * 4] := Cardinal(S.X);
    FStampData[3 + (ClearCnt + WriteCnt) * 4] := Cardinal(S.Y);
    FStampData[4 + (ClearCnt + WriteCnt) * 4] := Cardinal(S.Z);
    FStampData[5 + (ClearCnt + WriteCnt) * 4] := EncodeStampField(S);
    Inc(WriteCnt);
    Inc(Total);
  end;

  FStampData[0] := Cardinal(ClearCnt);
  FStampData[1] := Cardinal(WriteCnt);
  Result := (ClearCnt > 0) or (WriteCnt > 0);
  if not Result then
    Exit;
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, FUnitStampBuf);
  glBufferData(GL_SHADER_STORAGE_BUFFER,
    NativeInt((2 + (ClearCnt + WriteCnt) * 4) * 4), @FStampData[0], GL_DYNAMIC_COPY);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
end;

{ Dispatches the UNITS compute pass (clear phase, then write phase) onto the
  CURRENT voxel page. The write phase also marks the 8x8x8 occupancy cells
  of every stamped voxel, so the DDA 8^3 skip in the raymarcher can never
  skip freshly stamped unit voxels between occupancy rebuilds. }
procedure TSkiaCatlingCommando3D.RunUnitsPass(ClearCnt, WriteCnt: Integer);
begin
  if (ClearCnt <= 0) and (WriteCnt <= 0) then
    Exit;
  if FOccTex = 0 then
    Exit; // no world yet (the first tick creates the occupancy texture)
  glUseProgram(FUnitsProgram);
  // the stamps always go onto the CURRENT page (binding 0)
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, FVoxels[FGridIndex]);
  // occupancy cells get marked in the same pass (image unit 1, writable)
  glBindImageTexture(1, FOccTex, 0, 1, 0, GL_WRITE_ONLY, GL_R8UI);
  glUniform3i(FLocUnits_Grid, FGridX, FGridY, FGridZ);
  if ClearCnt > 0 then
  begin
    glUniform1i(FLocUnits_Start, 0);
    glUniform1i(FLocUnits_Count, ClearCnt);
    glUniform1i(FLocUnits_Phase, 0);
    glDispatchCompute((ClearCnt + 63) div 64, 1, 1);
  end;
  // Barrier between the phases: ALL clears must be visible before the first
  // write lands, otherwise a write could race ahead of the clear of the very
  // same cell (e.g. a unit that moved onto its previous footprint).
  glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
  if WriteCnt > 0 then
  begin
    glUniform1i(FLocUnits_Start, ClearCnt);
    glUniform1i(FLocUnits_Count, WriteCnt);
    glUniform1i(FLocUnits_Phase, 1);
    glDispatchCompute((WriteCnt + 63) div 64, 1, 1);
  end;
  glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT or GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
end;

{ Held-key snapshot for the heli (SkiaVoxelComanche control scheme). }
function TSkiaCatlingCommando3D.HeliInputFromKeys: TSbxHeliInput;
begin
  FParamLock.Acquire;
  try
    Result.Fwd := FKeys[vkW] or FKeys[vkUp];
    Result.Back := FKeys[vkS] or FKeys[vkDown];
    Result.TurnLeft := FKeys[vkA] or FKeys[vkLeft];
    Result.TurnRight := FKeys[vkD] or FKeys[vkRight];
    Result.Up := FKeys[vkE];
    Result.Down := FKeys[vkQ];
    Result.ThrottleUp := FKeys[vkP];
    Result.ThrottleDown := FKeys[vkO];
    Result.FireRocket := FPendingRocket or FKeys[vkR] or FKeys[vkSpace];
    FPendingRocket := False;
  finally
    FParamLock.Release;
  end;
end;

{ =============================================================================
  CAMERA + PROJECTION HELPERS (worker thread)
============================================================================= }

{ Recomputes the ray-clip height FMaxActiveY and the raymarch distance
  FTMax once per render frame.
    - FMaxActiveY = tallest terrain column (sampled stride from the height
      map, so even a 2048-wide world stays cheap) and the highest flying
      heli, + 4 voxels of safety headroom, at least 24, clamped to GridY.
      The TREE CROWNS of the seeded scatter are real mtPlant voxels, so the
      heightmap reports them and this maximum includes them automatically
      - nothing extra to track.
    - FTMax = 320.0 on standard maps, up to 380.0 on 1024+ worlds (the fade
      band of the shader blends hits into the background over 40 voxels). }
procedure TSkiaCatlingCommando3D.UpdateMaxActiveY;
var
  I, Step, Best, H: Integer;
  U: TSbxUnit;
begin
  Best := 0;
  if FHeightValid and (FGridX > 0) and (FGridZ > 0) then
  begin
    // sample the heightmap with a stride that reads <= ~4096 columns
    Step := Max(1, (FGridX * FGridZ) div 4096);
    I := 0;
    while I < FGridX * FGridZ do
    begin
      H := FHeightMap[I];
      if H > Best then
        Best := H;
      Inc(I, Step);
    end;
  end;
  // flying helis can sit far above the tallest tower
  for I := 0 to FGame.UnitCount - 1 do
  begin
    U := FGame.Units[I];
    if (not U.Dying) and (U.Kind = sukHeli) and (Trunc(U.PosY) > Best) then
      Best := Trunc(U.PosY);
  end;
  FMaxActiveY := Best + 4;                    // safety headroom
  if FMaxActiveY < 24 then
    FMaxActiveY := 24;                        // minimum clip box height
  if FMaxActiveY > FGridY then
    FMaxActiveY := FGridY;                    // clamped to the grid
  FTMax := 320.0;
  if (FGridX >= 1024) or (FGridZ >= 1024) then
    FTMax := 380.0;
end;

{ Fills + uploads the SDF unit render buffer. CPU PREFILTER (frustum):
  a unit is dropped when
    - it sits behind the camera plane: dot(UnitPos - CamPos, CamFwd) < -4.0
    - or it is farther away than the raymarch limit + 8 voxels.
  The GPU then tests each surviving unit with a cheap ray-bounding-sphere
  distance before evaluating the full SDF (see SRC_RENDER). One record =
  12 floats: pos.x, pos.y, pos.z, heading, kindOrFlags, catState / heli
  pitch, turretYaw, shudder, laserVisTimer, laserTarget.x/y/z. The
  positions are the UN-ROUNDED Single sub-voxel coordinates - the SDFs
  move smoothly, only the voxel stamps round. kindflags bit 4 (+16) marks
  a MOVING catling (Speed > 0.15 or dig / freak-out state - the walk
  animation gate), and the two ROCKET SILOS ride along as extra records
  (bit 5 = +32) while they stand. }
procedure TSkiaCatlingCommando3D.UploadSdfUnits(const Eye, Fwd: TVec3);
var
  I, Cnt, S: Integer;
  U: TSbxUnit;
  MX, MY, MZ: Integer;
  DX, DY, DZ: Single;
  KindFlags: Single;
begin
  Cnt := 0;
  for I := 0 to FGame.UnitCount - 1 do
  begin
    if Cnt >= MAX_SDF_UNITS then
      Break;
    U := FGame.Units[I];
    if U.Dying then
      Continue;
    // frustum prefilter in VOXEL units: behind the camera plane
    // (dot < -4.0) or farther than tMax + 8.0 -> never uploaded at all
    DX := (U.CX * VOXEL_WORLD + FBoxMinX - Eye.X) / VOXEL_WORLD;
    DY := (U.PosY * VOXEL_WORLD + FBoxMinY - Eye.Y) / VOXEL_WORLD;
    DZ := (U.CZ * VOXEL_WORLD + FBoxMinZ - Eye.Z) / VOXEL_WORLD;
    if (DX * Fwd.X + DY * Fwd.Y + DZ * Fwd.Z) < -4.0 then
      Continue;
    if Sqrt(DX * DX + DY * DY + DZ * DZ) > (FTMax + 8.0) then
      Continue;
    // kind + team + state packed into one float: 0 = player catling,
    // 1 = enemy catling, 2 = player tank, 3 = enemy tank, 4 = player heli,
    // 5 = enemy heli (+8 while the unit shudders / is buried, +16 while a
    // catling is actually MOVING, +32 = rocket silo record)
    if U.IsEnemy then
      KindFlags := 1.0
    else
      KindFlags := 0.0;
    if U.Kind = sukTank then
      KindFlags := KindFlags + 2.0
    else if U.Kind = sukHeli then
      KindFlags := KindFlags + 4.0;
    if U.Buried or (U.Shudder > 0) then
      KindFlags := KindFlags + 8.0;
    { Bit 4 tells the shader the catling is actually MOVING (measured Speed >
      0.15 voxels/s or the dig / freak-out states) - only then does
      evalCatlingSDF swing the legs; a standing catling rests its paws
      calmly on the ground (legT = 0). }
    if (U.Kind = sukSoldier) and ((U.CurSpeed > 0.15) or
      (U.CatState in [1, 3])) then
      KindFlags := KindFlags + 16.0;
    FSdfUnitData[Cnt * 12] := U.CX;
    FSdfUnitData[Cnt * 12 + 1] := U.PosY;
    FSdfUnitData[Cnt * 12 + 2] := U.CZ;
    FSdfUnitData[Cnt * 12 + 3] := U.Angle;
    FSdfUnitData[Cnt * 12 + 4] := KindFlags;
    // slot 5: catlings carry their catState (SDF animation), helis carry
    // the lerped nose pitch (the shader decodes it per unit kind)
    if U.Kind = sukHeli then
      FSdfUnitData[Cnt * 12 + 5] := U.Pitch
    else
      FSdfUnitData[Cnt * 12 + 5] := U.CatState;
    FSdfUnitData[Cnt * 12 + 6] := U.TurretYaw;
    FSdfUnitData[Cnt * 12 + 7] := U.Shudder;
    { Slots 8..11 - the two-stage laser beam stays visible while
      LaserVisTimer > 0 (0.18 s after the shot), the target slots name the
      beam end point of the last shot. }
    FSdfUnitData[Cnt * 12 + 8] := U.LaserVisTimer;
    FSdfUnitData[Cnt * 12 + 9] := U.LaserTX;
    FSdfUnitData[Cnt * 12 + 10] := U.LaserTY;
    FSdfUnitData[Cnt * 12 + 11] := U.LaserTZ;
    Inc(Cnt);
  end;
  { The two ROCKET SILOS ride the same buffer as SDF records (kindflags
    bit 5) while they are intact - the render pass draws the flat ring +
    open hatch + team glow rim at exactly this position (the single anchor
    voxel alone would be almost invisible). SiloPos returns the silo
    ground line MY = BaseH; the record sits at the anchor centre
    (MX + 0.5, MY + 1.0, MZ + 0.5) = the floor surface. }
  for S := 0 to 1 do
  begin
    if Cnt >= MAX_SDF_UNITS then
      Break;
    if FGame.SiloIntact(S) and FGame.SiloPos(S, MX, MY, MZ) then
    begin
      FSdfUnitData[Cnt * 12] := MX + 0.5;
      FSdfUnitData[Cnt * 12 + 1] := MY + 1.0;
      FSdfUnitData[Cnt * 12 + 2] := MZ + 0.5;
      FSdfUnitData[Cnt * 12 + 3] := 0;              // heading unused
      FSdfUnitData[Cnt * 12 + 4] := 32.0 + S;       // bit5 silo, bit0 enemy
      FSdfUnitData[Cnt * 12 + 5] := 0;
      FSdfUnitData[Cnt * 12 + 6] := 0;
      FSdfUnitData[Cnt * 12 + 7] := 0;
      FSdfUnitData[Cnt * 12 + 8] := 0;
      FSdfUnitData[Cnt * 12 + 9] := 0;
      FSdfUnitData[Cnt * 12 + 10] := 0;
      FSdfUnitData[Cnt * 12 + 11] := 0;
      Inc(Cnt);
    end;
  end;
  FSdfUnitCount := Cnt;
  if Cnt > 0 then
  begin
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, FSdfUnitBuf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, NativeInt(Cnt * SDF_UNIT_FLOATS * 4),
      @FSdfUnitData[0], GL_DYNAMIC_COPY);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
  end;
end;

{ Uploads the TRACK MARKS (ring buffer, 96 records of X, Z, DirX, DirZ,
  Width, Age, MaxAge) and the FLAT DUST PUFFS (32 records of X, Y, Z,
  Radius, Age, MaxAge + pad) of the game layer into the FX SSBO
  (binding 11). Both live counts ride at the head of their section -
  SRC_RENDER reads them and the layout mirrors the shader constants
  (FX_DUST_BASE = 2 + 96 * 7 = 674). Pure render data: the records age in
  the game layer and never touch a single voxel. }
procedure TSkiaCatlingCommando3D.UploadFxBuffers;
var
  I, Cnt, DCnt: Integer;
  TM: TSbxTrackMark;
  DP: TSbxDustPuff;
begin
  FillChar(FFxData[0], SizeOf(FFxData), 0);
  Cnt := FGame.TrackCount;
  if Cnt > FX_TRACK_MAX then
    Cnt := FX_TRACK_MAX;
  FFxData[0] := Cnt;
  for I := 0 to Cnt - 1 do
  begin
    TM := FGame.Tracks[I];
    FFxData[1 + I * FX_REC_FLOATS] := TM.X;
    FFxData[1 + I * FX_REC_FLOATS + 1] := TM.Z;
    FFxData[1 + I * FX_REC_FLOATS + 2] := TM.DirX;
    FFxData[1 + I * FX_REC_FLOATS + 3] := TM.DirZ;
    FFxData[1 + I * FX_REC_FLOATS + 4] := TM.Width;
    FFxData[1 + I * FX_REC_FLOATS + 5] := TM.Age;
    FFxData[1 + I * FX_REC_FLOATS + 6] := TM.MaxAge;
  end;
  DCnt := FGame.DustCount;
  if DCnt > FX_DUST_MAX then
    DCnt := FX_DUST_MAX;
  FFxData[FX_DUST_BASE] := DCnt;
  for I := 0 to DCnt - 1 do
  begin
    DP := FGame.Dust[I];
    FFxData[FX_DUST_BASE + 1 + I * FX_REC_FLOATS] := DP.X;
    FFxData[FX_DUST_BASE + 1 + I * FX_REC_FLOATS + 1] := DP.Y;
    FFxData[FX_DUST_BASE + 1 + I * FX_REC_FLOATS + 2] := DP.Z;
    FFxData[FX_DUST_BASE + 1 + I * FX_REC_FLOATS + 3] := DP.Radius;
    FFxData[FX_DUST_BASE + 1 + I * FX_REC_FLOATS + 4] := DP.Age;
    FFxData[FX_DUST_BASE + 1 + I * FX_REC_FLOATS + 5] := DP.MaxAge;
    FFxData[FX_DUST_BASE + 1 + I * FX_REC_FLOATS + 6] := 0;
  end;
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, FFxBuf);
  glBufferData(GL_SHADER_STORAGE_BUFFER, SizeOf(FFxData), @FFxData[0],
    GL_DYNAMIC_COPY);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
end;

{ Chase camera of the directly controlled unit. Returns False while
  FGame.ControlledUnitIdx < 0 (the RTS / heli camera takes over then). The
  camera trails Pos + Heading of the unit: it sits behind and above the
  hull and looks at a point ahead of the nose. The eye and the look-at
  stay inside the world box; the sidebar (drawn AFTER the 3D frame, on
  top) therefore never gets overdrawn by the chase view - the play field
  rectangle keeps its full extent for the unit. The yaw eases behind the
  unit heading so quick turns swing the camera smoothly. }
function TSkiaCatlingCommando3D.ComputeChaseCamera(out Eye, Fwd, Right, Up: TVec3): Boolean;
const
  WORLD_UP: TVec3 = (X: 0.0; Y: 1.0; Z: 0.0);
var
  U: TSbxUnit;
  Diff, BackDist, SideOff, CamX, CamZ, CamY, LookX, LookY, LookZ: Single;
  GX, GZ: Integer;
begin
  Result := False;
  U := FGame.ControlledUnit;
  if U = nil then
    Exit;
  Result := True;

  // Shortest-arc wrap so crossing 0 / 2*PI never whips the camera around.
  Diff := U.Angle - FChaseYaw;
  while Diff > PI do
    Diff := Diff - 2.0 * PI;
  while Diff < -PI do
    Diff := Diff + 2.0 * PI;
  FChaseYaw := FChaseYaw + Diff * 0.18;

  if U.Kind = sukHeli then
  begin
    BackDist := 18.0;
    SideOff := 3.5;
    CamY := U.PosY + 9.0;
    LookY := U.PosY + 0.5;
  end
  else if U.Kind = sukTank then
  begin
    BackDist := 15.0;
    SideOff := 3.0;
    CamY := U.BaseY + U.FH + 8.5;
    LookY := U.BaseY + U.FH * 0.5;
  end
  else
  begin
    BackDist := 13.0;
    SideOff := 2.5;
    CamY := U.BaseY + U.FH + 7.5;
    LookY := U.BaseY + U.FH * 0.5;
  end;

  // Elevated over-the-shoulder angle behind the unit.
  CamX := EnsureRange(U.CX - Cos(FChaseYaw) * BackDist - Sin(FChaseYaw) * SideOff,
    1.5, FGridX - 2.5);
  CamZ := EnsureRange(U.CZ - Sin(FChaseYaw) * BackDist + Cos(FChaseYaw) * SideOff,
    1.5, FGridZ - 2.5);

  // Keep the camera above the terrain column it sits over.
  if FHeightValid then
  begin
    GX := ClampI(Round(CamX), 0, FGridX - 1);
    GZ := ClampI(Round(CamZ), 0, FGridZ - 1);
    if CamY < FHeightMap[GX + FGridX * GZ] + 3.0 then
      CamY := FHeightMap[GX + FGridX * GZ] + 3.0;
  end;
  CamY := EnsureRange(CamY, 2.0, FGridY - 1.5);

  Eye.X := FBoxMinX + CamX * VOXEL_WORLD;
  Eye.Y := FBoxMinY + CamY * VOXEL_WORLD;
  Eye.Z := FBoxMinZ + CamZ * VOXEL_WORLD;

  LookX := EnsureRange(U.CX + Cos(U.Angle) * 6.0, 0.0, FGridX - 1.0);
  LookZ := EnsureRange(U.CZ + Sin(U.Angle) * 6.0, 0.0, FGridZ - 1.0);
  Fwd.X := FBoxMinX + LookX * VOXEL_WORLD - Eye.X;
  Fwd.Y := FBoxMinY + LookY * VOXEL_WORLD - Eye.Y;
  Fwd.Z := FBoxMinZ + LookZ * VOXEL_WORLD - Eye.Z;
  Fwd := VecNormalize(Fwd);
  Right := VecNormalize(VecCross(Fwd, WORLD_UP));
  Up := VecCross(Right, Fwd);
end;

{ Builds the unified per-tick control input of the directly controlled unit
  from the held keys and the pending fire/dig flags. The mouse-side intents
  (LMB fire, RMB dig, TurretYaw from the pick) are fed through the pending
  flags below and merged in here. }
function TSkiaCatlingCommando3D.ControlInputFromKeys: TSbxControlInput;
var
  U: TSbxUnit;
  FX, FZ: Single;
begin
  FillChar(Result, SizeOf(Result), 0);
  U := FGame.ControlledUnit;
  if U = nil then
  begin
    // nothing controlled: still drain the pending one-shot flags
    FParamLock.Acquire;
    try
      FPendingControlFire := False;
      FPendingControlDig := False;
    finally
      FParamLock.Release;
    end;
    Exit;
  end;
  FParamLock.Acquire;
  try
    Result.MoveFwd := FKeys[vkW] or FKeys[vkUp];
    Result.MoveBack := FKeys[vkS] or FKeys[vkDown];
    Result.MoveLeft := FKeys[vkA] or FKeys[vkLeft];
    Result.MoveRight := FKeys[vkD] or FKeys[vkRight];
    Result.Up := FKeys[vkE];
    Result.Down := FKeys[vkQ];
    { Per-kind meaning of Q/E: a HELI uses Q/E for descend/climb, a CATLING
      uses Q for freak-out / vomit and E (or RMB) for the 1:1 dig - the keys
      never clash because exactly one unit is controlled. }
    if U.Kind = sukSoldier then
    begin
      Result.Special := FKeys[vkQ] or FKeys[vkV];
      Result.Up := False;
      Result.Down := False;
      Result.Dig := FPendingControlDig or FKeys[vkE];
    end
    else
    begin
      Result.Special := False;
      Result.Dig := FPendingControlDig;
    end;
    Result.Fire := FPendingControlFire or FKeys[vkSpace];
    FPendingControlFire := False;
    FPendingControlDig := False;
  finally
    FParamLock.Release;
  end;
  { Tank: the turret follows the mouse pick - the 3D pick point converted
    into an absolute yaw around the hull. Catlings dig towards the pick,
    helis keep WASD only. }
  if (U.Kind = sukTank) and (FPickMode > 0) then
  begin
    if FPickMode = 1 then
    begin
      FX := FPickX + 0.5;
      FZ := FPickZ + 0.5;
    end
    else
    begin
      FX := FPickGX + 0.5;
      FZ := FPickGZ + 0.5;
    end;
    Result.TurretYaw := ArcTan2(FZ - U.CZ, FX - U.CX);
  end
  else
    Result.TurretYaw := U.TurretYaw;
end;

{ First-person cockpit camera of the helicopter (Heli mode only). }
procedure TSkiaCatlingCommando3D.ComputeHeliCamera(out Eye, Fwd, Right, Up: TVec3);
const
  WORLD_UP: TVec3 = (X: 0.0; Y: 1.0; Z: 0.0);
var
  H: TSbxHeli;
  CP, SP: Single;
begin
  H := FGame.Heli;
  Eye.X := FBoxMinX + H.X * VOXEL_WORLD;
  Eye.Y := FBoxMinY + (H.Y + 1.2) * VOXEL_WORLD;
  Eye.Z := FBoxMinZ + H.Z * VOXEL_WORLD;
  CP := Cos(H.Pitch);
  SP := Sin(H.Pitch);
  Fwd.X := Cos(H.Yaw) * CP;
  Fwd.Y := SP;
  Fwd.Z := Sin(H.Yaw) * CP;
  Right := VecNormalize(VecCross(Fwd, WORLD_UP));
  Up := VecCross(Right, Fwd);
end;

function TSkiaCatlingCommando3D.VoxelToWorld(X, Y, Z: Integer): TVec3;
begin
  Result.X := FBoxMinX + (X + 0.5) * VOXEL_WORLD;
  Result.Y := FBoxMinY + (Y + 0.5) * VOXEL_WORLD;
  Result.Z := FBoxMinZ + (Z + 0.5) * VOXEL_WORLD;
end;

{ Projects a world point onto the view (uses the camera of the last rendered
  frame). Returns (-1, -1) when the point is behind the camera. }
function TSkiaCatlingCommando3D.WorldToView(const P: TVec3): TPointF;
var
  D: TVec3;
  F, Sx, Sy: Single;
begin
  Result := PointF(-1, -1);
  D.X := P.X - FCamEye.X;
  D.Y := P.Y - FCamEye.Y;
  D.Z := P.Z - FCamEye.Z;
  F := VecDot(D, FCamFwd);
  if F <= 0.02 then
    Exit;
  if (Abs(FCamTanX) < 0.0001) or (Abs(FCamTanY) < 0.0001) then
    Exit;
  Sx := VecDot(D, FCamRight) / (F * FCamTanX);
  Sy := VecDot(D, FCamUp) / (F * FCamTanY);
  Result := PointF(FViewW * 0.5 + Sx * FViewW * 0.5, FViewH * 0.5 - Sy * FViewH * 0.5);
end;

{ =============================================================================
  MINIMAP (top right; Build/Mortar only - the Heli mode shows the radar)
============================================================================= }

function TSkiaCatlingCommando3D.MinimapRect(W, H: Single): TRectF;
const
  MMW = 132.0;
var
  Side: Boolean;
begin
  Result := RectF(0, 0, 0, 0);
  if (W < 460) or (H < 320) then
    Exit;
  FParamLock.Acquire;
  try
    Side := FSidebarRight;
  finally
    FParamLock.Release;
  end;
  if Side then
    Result := RectF(W - MMW - SIDEBAR_WIDTH - 20, 10, W - SIDEBAR_WIDTH - 20, 10 + MMW)
  else
    Result := RectF(W - MMW - 10, 10, W - 10, 10 + MMW);
end;

{ Free play-field rectangle: the viewport WITHOUT the sidebar strip (the
  sidebar docks left or right and is SIDEBAR_WIDTH wide). Everything drawn
  by the cockpit / radar is aligned and clipped to this rect so the
  instruments never slide under the sidebar. }
function TSkiaCatlingCommando3D.PlayRect(W, H: Single): TRectF;
var
  Side: Boolean;
begin
  FParamLock.Acquire;
  try
    Side := FSidebarRight;
  finally
    FParamLock.Release;
  end;
  if Side then
    Result := RectF(0, 0, W - SIDEBAR_WIDTH - 16, H)
  else
    Result := RectF(SIDEBAR_WIDTH + 16, 0, W, H);
end;

procedure TSkiaCatlingCommando3D.RebuildMinimapImage;
var
  Info: TSkImageInfo;
  X, Z, H, M, Idx: Integer;
  T: Single;
  BR_, BG, BB: Integer;
begin
  if not FHeightValid then
    Exit;
  FMinimapImage := nil;
  SetLength(FMinimapBits, FGridX * FGridZ * 4);
  if Length(FMinimapBits) = 0 then
    Exit;
  for Z := 0 to FGridZ - 1 do
    for X := 0 to FGridX - 1 do
    begin
      H := FHeightMap[X + FGridX * Z];
      M := FSurfaceMap[X + FGridX * Z];
      Idx := (X + FGridX * Z) * 4;
      // the REAL surface material colours each column (sand ochre,
      // water blue, wall grey, wood brown, lava orange), lightly shaded by
      // height so ridges stay readable. BGRA8888 byte order: [B, G, R, A].
      T := H / Max(1, FGridY * 0.75);
      if T > 1 then
        T := 1;
      case M of
        Ord(TMaterialType.mtWater):
        begin
          BB := 130; BG := 60; BR_ := 30;   // deep water blue
        end;
        Ord(TMaterialType.mtWall):
        begin
          BB := 96; BG := 96; BR_ := 104;   // grey stone
        end;
        Ord(TMaterialType.mtWood):
        begin
          BB := 30; BG := 82; BR_ := 138;   // brown wood
        end;
        Ord(TMaterialType.mtLava):
        begin
          BB := 8; BG := 80; BR_ := 235;    // glowing orange
        end;
        Ord(TMaterialType.mtPlant):
        begin
          BB := 34; BG := 128; BR_ := 44;   // green plants
        end;
        Ord(TMaterialType.mtIce):
        begin
          BB := 235; BG := 195; BR_ := 150; // pale ice
        end;
      else
        begin
          // default: sand ochre, brighter towards ridges
          BB := 90; BG := 150; BR_ := 215;
        end;
      end;
      // height shading: brighter on top, darker in the valleys (never below
      // 55% so the material hue always stays recognizable)
      if H <= 1 then
      begin
        FMinimapBits[Idx] := 110;     // B
        FMinimapBits[Idx + 1] := 45;  // G
        FMinimapBits[Idx + 2] := 30;  // R  (trench water)
      end
      else
      begin
        FMinimapBits[Idx] := Trunc(BB * (0.55 + 0.45 * T));
        FMinimapBits[Idx + 1] := Trunc(BG * (0.55 + 0.45 * T));
        FMinimapBits[Idx + 2] := Trunc(BR_ * (0.55 + 0.45 * T));
      end;
      // image alpha ~0.78: the 3D field shines through the minimap
      FMinimapBits[Idx + 3] := 199;
    end;
  Info := TSkImageInfo.Create(FGridX, FGridZ, TSkColorType.BGRA8888, TSkAlphaType.Premul);
  FMinimapImage := TSkImage.MakeFromRaster(Info, Pointer(FMinimapBits), FGridX * 4);
  FMinimapDirty := False;
end;

procedure TSkiaCatlingCommando3D.DrawMinimap(const ACanvas: ISkCanvas; ViewW, ViewH: Integer);
var
  MM: TRectF;
  Paint: ISkPaint;
  I: Integer;
  U: TSbxUnit;
  P: TSbxProjectile;
  Pt: TPointF;
begin
  if not FHeightValid then
    Exit;
  MM := MinimapRect(ViewW, ViewH);
  if MM.Width <= 0 then
    Exit;
  if FMinimapDirty then
    RebuildMinimapImage;
  Paint := TSkPaint.Create(TSkPaintStyle.Fill);
  Paint.AntiAlias := True;
  // lightly transparent frame/background so the field shows through
  Paint.Color := $880B0E18;
  ACanvas.DrawRoundRect(RectF(MM.Left - 4, MM.Top - 4, MM.Right + 4, MM.Bottom + 4), 6, 6, Paint);
  if FMinimapImage <> nil then
    ACanvas.DrawImageRect(FMinimapImage, RectF(0, 0, FGridX, FGridZ), MM, TSkSamplingOptions.Medium);
  // frame
  Paint.Style := TSkPaintStyle.Stroke;
  Paint.StrokeWidth := 1.5;
  Paint.Color := $C0E6ECF5;
  ACanvas.DrawRect(MM, Paint);
  Paint.Style := TSkPaintStyle.Fill;
  // units
  for I := 0 to FGame.UnitCount - 1 do
  begin
    U := FGame.Units[I];
    if U.Dying then
      Continue;
    if U.IsEnemy then
      Paint.Color := $FF6A74FF
    else
      Paint.Color := $FF3CD96A;
    if U.Selected then
      Paint.Color := TAlphaColors.White;
    Pt.X := MM.Left + (U.CX / FGridX) * MM.Width;
    Pt.Y := MM.Top + (U.CZ / FGridZ) * MM.Height;
    ACanvas.DrawCircle(Pt, 2.2, Paint);
  end;
  { The heli is a regular unit - every live sukHeli of the shared list is
  drawn with the cyan heli dot (the FHeli mirror stays at the base
  position). }
  for I := 0 to FGame.UnitCount - 1 do
  begin
    U := FGame.Units[I];
    if U.Dying or (U.Kind <> sukHeli) then
      Continue;
    Paint.Color := $FF66E0FF;
    Pt.X := MM.Left + (U.CX / FGridX) * MM.Width;
    Pt.Y := MM.Top + (U.CZ / FGridZ) * MM.Height;
    ACanvas.DrawCircle(Pt, 2.6, Paint);
  end;
  // projectiles
  for I := 0 to FGame.ProjCount - 1 do
  begin
    P := FGame.Projs[I];
    if P.Enemy then
      Paint.Color := $FFFFA040
    else
      Paint.Color := $FFFFF060;
    Pt.X := MM.Left + (Max(0.0, Min(P.X, FGridX - 1.0)) / FGridX) * MM.Width;
    Pt.Y := MM.Top + (Max(0.0, Min(P.Z, FGridZ - 1.0)) / FGridZ) * MM.Height;
    ACanvas.DrawCircle(Pt, 1.6, Paint);
  end;
end;

{ =============================================================================
  WORLD SIZE COMBOBOX

  The closed row lives in the sidebar ([-] label [+], see ComputeToolbar);
  clicking the label (BTN_WORLD_COMBO) opens this dropdown list ON TOP of
  the sidebar strip below that row. The list shows WORLD_COMBO_ROWS of the
  fourteen presets (scrollable with the mouse wheel while open, hit rows
  carry ids 1000 + preset index, see HitTestWorldCombo in MouseDown).
============================================================================= }
procedure TSkiaCatlingCommando3D.DrawWorldCombo(const ACanvas: ISkCanvas; ViewW, ViewH: Integer);
const
  ROW_H = 22.0;
  LIST_W = 150.0;
var
  Paint: ISkPaint;
  Typeface: ISkTypeface;
  SmallFont: ISkFont;
  TB: TPowderToolbar;
  ComboRect, ListRect, RowRect: TRectF;
  I, Row, First: Integer;
  Txt: string;
begin
  if not FWorldComboOpen then
    Exit;
  TB := ComputeToolbar(ViewW, ViewH);
  if TB.Count = 0 then
    Exit;
  // locate the closed combo row inside the sidebar
  ComboRect := RectF(0, 0, 0, 0);
  for I := 0 to TB.Count - 1 do
    if TB.Buttons[I].ID = BTN_WORLD_COMBO then
    begin
      ComboRect := TB.Buttons[I].Rect;
      Break;
    end;
  if ComboRect.Width <= 0 then
    Exit;
  // the list opens right below the closed row, inside the sidebar strip
  ListRect := RectF(TB.BarRect.Left + 6, ComboRect.Bottom + 4,
    TB.BarRect.Left + 6 + LIST_W, ComboRect.Bottom + 4 + ROW_H * WORLD_COMBO_ROWS);
  Typeface := TSkTypeface.MakeDefault;
  SmallFont := TSkFont.Create(Typeface, 9);
  Paint := TSkPaint.Create(TSkPaintStyle.Fill);
  Paint.AntiAlias := True;
  Paint.Color := $F60B0E18;
  ACanvas.DrawRoundRect(ListRect, 6, 6, Paint);
  // visible window: scroll offset FWorldComboScroll
  First := FWorldComboScroll;
  if First < 0 then
    First := 0;
  if First > WORLD_PRESET_COUNT - WORLD_COMBO_ROWS then
    First := WORLD_PRESET_COUNT - WORLD_COMBO_ROWS;
  for Row := 0 to WORLD_COMBO_ROWS - 1 do
  begin
    I := First + Row;
    if I >= WORLD_PRESET_COUNT then
      Break;
    RowRect := RectF(ListRect.Left + 4, ListRect.Top + Row * ROW_H,
      ListRect.Right - 4, ListRect.Top + (Row + 1) * ROW_H);
    if I = FGridPreset then
    begin
      Paint.Style := TSkPaintStyle.Fill;
      Paint.Color := $FF26334A;
      ACanvas.DrawRoundRect(RowRect, 3, 3, Paint);
    end;
    Paint.Style := TSkPaintStyle.Fill;
    if I = FGridPreset then
      Paint.Color := $FFE0E8F5
    else
      Paint.Color := $FFE6ECF5;
    Txt := WORLD_CAPTIONS[I];
    ACanvas.DrawSimpleText(Txt, RowRect.Left + 8, RowRect.Top + 15, SmallFont, Paint);
  end;
  Paint.Style := TSkPaintStyle.Stroke;
  Paint.StrokeWidth := 1.2;
  Paint.Color := $80FFFFFF;
  ACanvas.DrawRoundRect(ListRect, 6, 6, Paint);
end;

procedure TSkiaCatlingCommando3D.DrawCockpit(const ACanvas: ISkCanvas; const APlay: TRectF);
var
  Paint: ISkPaint;
  Typeface: ISkTypeface;
  Font: ISkFont;
  H: TSbxHeli;
  CX, BY, PW, PitchOff, Rad, Scale: Single;
  I: Integer;
  U: TSbxUnit;
  RX, RY, DX, DZ: Single;
  Pt: TPointF;
  Txt: string;
begin
  H := FGame.Heli;
  Typeface := TSkTypeface.MakeDefault;
  Font := TSkFont.Create(Typeface, 10);
  Paint := TSkPaint.Create(TSkPaintStyle.Stroke);
  Paint.AntiAlias := True;
  Paint.StrokeCap := TSkStrokeCap.Round;

  // everything below is drawn RELATIVE to the play field (APlay) and
  // clipped to it - the cockpit (including the radar) never slides under
  // the sidebar, whatever side it is docked to.
  ACanvas.Save;
  ACanvas.ClipRect(APlay);
  PW := APlay.Width;

  if not H.Alive then
  begin
    Paint.Style := TSkPaintStyle.Fill;
    Paint.Color := $D8201005;
    ACanvas.DrawRoundRect(RectF(APlay.Left + PW * 0.3, APlay.Top + APlay.Height * 0.4,
      APlay.Left + PW * 0.7, APlay.Top + APlay.Height * 0.4 + 40), 8, 8, Paint);
    Paint.Color := $FFFF8060;
    ACanvas.DrawSimpleText('HELI DOWN - RESPAWNING', APlay.Left + PW * 0.34,
      APlay.Top + APlay.Height * 0.4 + 25, Font, Paint);
    ACanvas.Restore; // release the clip before leaving
    Exit;
  end;

  CX := APlay.Left + PW * 0.5;
  BY := APlay.Bottom;
  PitchOff := -H.Pitch * 80.0;

  // ---- top frame + artificial horizon (Comanche cockpit lines) ----------
  Paint.Color := $FF2A2A2A;
  Paint.StrokeWidth := 8.0;
  ACanvas.DrawLine(PointF(APlay.Left, APlay.Top + 20 + PitchOff),
    PointF(APlay.Left + PW * 0.2, APlay.Top + 45 + PitchOff), Paint);
  ACanvas.DrawLine(PointF(APlay.Left + PW * 0.2, APlay.Top + 45 + PitchOff),
    PointF(CX, APlay.Top + 35 + PitchOff), Paint);
  ACanvas.DrawLine(PointF(CX, APlay.Top + 35 + PitchOff),
    PointF(APlay.Left + PW * 0.8, APlay.Top + 45 + PitchOff), Paint);
  ACanvas.DrawLine(PointF(APlay.Left + PW * 0.8, APlay.Top + 45 + PitchOff),
    PointF(APlay.Right, APlay.Top + 20 + PitchOff), Paint);
  ACanvas.DrawLine(PointF(APlay.Left + PW * 0.15, APlay.Top + 40 + PitchOff),
    PointF(APlay.Left + PW * 0.85, APlay.Top + 40 + PitchOff), Paint);

  // ---- bottom console trapezoid ------------------------------------------
  Paint.StrokeWidth := 24.0;
  ACanvas.DrawLine(PointF(APlay.Left, BY - 100), PointF(APlay.Left + PW * 0.15, BY - 110), Paint);
  ACanvas.DrawLine(PointF(APlay.Left + PW * 0.15, BY - 110), PointF(CX - 120, BY - 60), Paint);
  ACanvas.DrawLine(PointF(CX - 120, BY - 60), PointF(CX + 120, BY - 60), Paint);
  ACanvas.DrawLine(PointF(CX + 120, BY - 60), PointF(APlay.Left + PW * 0.85, BY - 110), Paint);
  ACanvas.DrawLine(PointF(APlay.Left + PW * 0.85, BY - 110), PointF(APlay.Right, BY - 100), Paint);

  // ---- radar (units of both teams, rotated so heli-forward is up) -------
  // anchored at the RIGHT edge of the play field, clear of the sidebar
  Rad := 46.0;
  Pt := PointF(APlay.Right - 96, BY - 74);
  Paint.Style := TSkPaintStyle.Fill;
  Paint.Color := $A6002010;
  ACanvas.DrawCircle(Pt, Rad, Paint);
  Paint.Style := TSkPaintStyle.Stroke;
  Paint.StrokeWidth := 2.0;
  Paint.Color := $FF3CA96A;
  ACanvas.DrawCircle(Pt, Rad, Paint);
  Paint.StrokeWidth := 1.0;
  Paint.Color := $603CA96A;
  ACanvas.DrawCircle(Pt, Rad * 0.66, Paint);
  ACanvas.DrawCircle(Pt, Rad * 0.33, Paint);
  Scale := Rad / 64.0; // radar range: 64 voxels
  // sweep line
  ACanvas.DrawLine(Pt, PointF(Pt.X + Cos(FGame.GameTime * 3.0) * Rad,
    Pt.Y + Sin(FGame.GameTime * 3.0) * Rad), Paint);
  Paint.Style := TSkPaintStyle.Fill;
  for I := 0 to FGame.UnitCount - 1 do
  begin
    U := FGame.Units[I];
    if U.Dying then
      Continue;
    DX := U.CX - H.X;
    DZ := U.CZ - H.Z;
    if (DX * DX + DZ * DZ) > (64.0 * 64.0) then
      Continue;
    // right vector = (-sin(yaw), cos(yaw)), forward = (cos(yaw), sin(yaw))
    RX := DX * (-Sin(H.Yaw)) + DZ * Cos(H.Yaw);
    RY := DX * Cos(H.Yaw) + DZ * Sin(H.Yaw);
    if U.IsEnemy then
      Paint.Color := $FFFF6A5A
    else
      Paint.Color := $FF3CD96A;
    ACanvas.DrawCircle(PointF(Pt.X + RX * Scale, Pt.Y - RY * Scale), 2.0, Paint);
  end;
  Paint.Color := $FF66E0FF;
  ACanvas.DrawCircle(Pt, 2.6, Paint);

  // ---- instruments: HP bar, throttle bar, altitude, rocket lamps ---------
  Paint.Style := TSkPaintStyle.Fill;
  // HP (anchored at the left edge of the play field)
  Paint.Color := $FF30343C;
  ACanvas.DrawRect(RectF(APlay.Left + 20, BY - 44, APlay.Left + 124, BY - 36), Paint);
  Paint.Color := $FFB03A2E;
  if H.MaxHP > 0 then
    ACanvas.DrawRect(RectF(APlay.Left + 20, BY - 44, APlay.Left + 20 + 104 * (H.HP / H.MaxHP), BY - 36), Paint);
  Paint.Color := $FFE6ECF5;
  ACanvas.DrawSimpleText(Format('HP %d/%d', [H.HP, H.MaxHP]), APlay.Left + 20, BY - 50, Font, Paint);
  // throttle
  Paint.Color := $FF30343C;
  ACanvas.DrawRect(RectF(APlay.Left + 20, BY - 24, APlay.Left + 124, BY - 16), Paint);
  Paint.Color := $FF2E9ACD;
  ACanvas.DrawRect(RectF(APlay.Left + 20, BY - 24, APlay.Left + 20 + 104 * H.Throttle, BY - 16), Paint);
  Paint.Color := $FFE6ECF5;
  ACanvas.DrawSimpleText(Format('THR %d%%', [Round(H.Throttle * 100)]), APlay.Left + 20, BY - 30, Font, Paint);
  // altitude + heading
  Txt := Format('ALT %d', [Round(H.Y)]);
  ACanvas.DrawSimpleText(Txt, CX - 140, BY - 70, Font, Paint);
  Txt := Format('HDG %d', [Round(H.Yaw * 180 / PI) mod 360]);
  ACanvas.DrawSimpleText(Txt, CX + 90, BY - 70, Font, Paint);
  // rocket lamps: the next pylon to fire glows, the other one is dim
  if H.RocketSide < 0 then
  begin
    Paint.Color := $FF3CD96A;
    ACanvas.DrawCircle(PointF(CX - 60, BY - 76), 4, Paint);
    Paint.Color := $FF23343A;
    ACanvas.DrawCircle(PointF(CX + 60, BY - 76), 4, Paint);
  end
  else
  begin
    Paint.Color := $FF23343A;
    ACanvas.DrawCircle(PointF(CX - 60, BY - 76), 4, Paint);
    Paint.Color := $FF3CD96A;
    ACanvas.DrawCircle(PointF(CX + 60, BY - 76), 4, Paint);
  end;

  ACanvas.Restore; // end of the play-field clip
end;

{ The chase-camera HUD of the directly controlled unit - a compact bottom
  strip with the unit name, its voxel HP and the control hints (WASD /
  mouse / LMB / RMB / F-Esc), clipped to the play field. }
procedure TSkiaCatlingCommando3D.DrawChaseHints(const ACanvas: ISkCanvas; const APlay: TRectF);
var
  Paint: ISkPaint;
  Font: ISkFont;
  U: TSbxUnit;
  Txt: string;
  BY: Single;
begin
  U := FGame.ControlledUnit;
  if U = nil then
    Exit;
  Paint := TSkPaint.Create(TSkPaintStyle.Fill);
  Paint.AntiAlias := True;
  Font := TSkFont.Create(TSkTypeface.MakeDefault, 10);
  BY := APlay.Bottom;
  // backing strip
  Paint.Color := $D8101420;
  ACanvas.DrawRoundRect(RectF(APlay.Left + 12, BY - 34, APlay.Left + 360, BY - 8), 6, 6, Paint);
  // HP bar of the unit (live voxels / voxels at spawn)
  Paint.Color := $FF30343C;
  ACanvas.DrawRect(RectF(APlay.Left + 20, BY - 24, APlay.Left + 124, BY - 16), Paint);
  if U.Total > 0 then
  begin
    Paint.Color := $FF3CD96A;
    ACanvas.DrawRect(RectF(APlay.Left + 20, BY - 24,
      APlay.Left + 20 + 104 * (U.Alive / U.Total), BY - 16), Paint);
  end;
  Paint.Color := $FFE6ECF5;
  case U.Kind of
    sukSoldier:
      Txt := 'Catling: WASD walk, LMB laser, RMB/E dig, V freak-out';
    sukTank:
      Txt := 'Tank: WASD drive, mouse turret, LMB cannon';
  else
    Txt := 'Heli: WASD fly, Q/E altitude, LMB laser';
  end;
  ACanvas.DrawSimpleText(Txt, APlay.Left + 20, BY - 30, Font, Paint);
  Txt := Format('%s  %d/%d  (F / Esc = RTS)', [TSbxUnit.KindName(U.Kind), U.Alive, U.Total]);
  ACanvas.DrawSimpleText(Txt, APlay.Left + 132, BY - 30, Font, Paint);
end;

{ =============================================================================
  GAME OVERLAY (worker thread, drawn after the HUD)
============================================================================= }

procedure TSkiaCatlingCommando3D.DrawGameOverlay(const ACanvas: ISkCanvas; ViewW, ViewH: Integer);
var
  Paint: ISkPaint;
  I, SelCount: Integer;
  U, T: TSbxUnit;
  P: TSbxProjectile;
  W3, W3E: TVec3;
  Pt, Pt2, SelStart, SelEnd: TPointF;
  SelRect: TRectF;
  Selecting: Boolean;
  Play: TRectF;
  SmallFont2: ISkFont;
  { dig tool preview state }
  DigUI: Boolean;
  DMode: Integer;
  DPX, DPY, DPZ, DGX, DGZ: Integer;
begin
  Paint := TSkPaint.Create(TSkPaintStyle.Fill);
  Paint.AntiAlias := True;
  // small font of the BURIED status tags
  SmallFont2 := TSkFont.Create(TSkTypeface.MakeDefault, 9);

  // open world size dropdown: drawn on top of the play field
  DrawWorldCombo(ACanvas, ViewW, ViewH);

  if FMode <> sbmHeli then
    DrawMinimap(ACanvas, ViewW, ViewH);

  if not FGame.Ready then
    Exit;

  // ---- projectile tracers (all modes) --------------------------------------
  for I := 0 to FGame.ProjCount - 1 do
  begin
    P := FGame.Projs[I];
    Pt := WorldToView(VoxelToWorld(Trunc(P.X), Trunc(P.Y), Trunc(P.Z)));
    if (Pt.X < 0) or (Pt.Y < 0) then
      Continue;
    case P.Kind of
      pkRocket:
        Paint.Color := $FFFF6A30;
      pkShell:
        if P.Enemy then
          Paint.Color := $FFFF5040
        else
          Paint.Color := $FF50FFE0;
    else
      Paint.Color := $FFFFE060;
    end;
    ACanvas.DrawCircle(Pt, 2.2, Paint);
  end;

  { DIG TOOL preview - while the left button is held in the dig mode, a thin
    cyan line runs from the pressed START pick to the CURRENT cursor pick
    (the future tunnel line; without the drag it just marks the hide-hole
    spot). }
  if FMode = sbmDig then
  begin
    FParamLock.Acquire;
    try
      DigUI := FDigDragUI;
      DMode := FDigStartMode;
      DPX := FDigStartPX;
      DPY := FDigStartPY;
      DPZ := FDigStartPZ;
      DGX := FDigStartGX;
      DGZ := FDigStartGZ;
    finally
      FParamLock.Release;
    end;
    if DigUI and (DMode > 0) and (FPickMode > 0) then
    begin
      // start world point of the pressed pick
      if DMode = 1 then
        W3 := VoxelToWorld(DPX, DPY, DPZ)
      else
        W3 := VoxelToWorld(DGX, FGame.TerrainY(DGX, DGZ), DGZ);
      Pt := WorldToView(W3);
      if (Pt.X >= 0) and (Pt.Y >= 0) then
      begin
        // end world point = the current cursor pick (worker side)
        if FPickMode = 1 then
          W3E := VoxelToWorld(FPickX, FPickY, FPickZ)
        else
          W3E := VoxelToWorld(FPickGX, FGame.TerrainY(FPickGX, FPickGZ), FPickGZ);
        Pt2 := WorldToView(W3E);
        if (Pt2.X >= 0) and (Pt2.Y >= 0) then
        begin
          Paint.Style := TSkPaintStyle.Stroke;
          Paint.StrokeWidth := 1.6;
          Paint.Color := $FF40E0FF;   // thin cyan preview line
          ACanvas.DrawLine(Pt, Pt2, Paint);
          Paint.Style := TSkPaintStyle.Fill;
          Paint.Color := $CC40E0FF;
          ACanvas.DrawCircle(Pt, 3.0, Paint);   // start spot marker
          Paint.Color := $FFB8C4D8;
        end;
      end;
    end;
  end;

  if FMode = sbmHeli then
  begin
    // a directly controlled unit uses the chase camera instead of
    // the fixed cockpit - the cockpit stays for the plain Heli mode view.
    if FGame.ControlledUnitIdx >= 0 then
    begin
      Play := PlayRect(ViewW, ViewH);
      DrawChaseHints(ACanvas, Play);
      Exit;
    end;
    // cockpit + radar clipped inside the free play field
    Play := PlayRect(ViewW, ViewH);
    DrawCockpit(ACanvas, Play);
    Exit;
  end;

  if FMode = sbmMortar then
  begin
    // aim crosshair at the 3D cursor pick
    if (FPickMode = 1) or (FPickMode = 2) then
    begin
      if FPickMode = 1 then
        W3 := VoxelToWorld(FPickX, FPickY, FPickZ)
      else
        W3 := VoxelToWorld(FPickGX, 0, FPickGZ);
      Pt := WorldToView(W3);
      if (Pt.X >= 0) and (Pt.Y >= 0) then
      begin
        Paint.Style := TSkPaintStyle.Stroke;
        Paint.StrokeWidth := 1.6;
        Paint.Color := $D8FFE060;
        ACanvas.DrawCircle(Pt, 14, Paint);
        ACanvas.DrawLine(PointF(Pt.X - 20, Pt.Y), PointF(Pt.X - 6, Pt.Y), Paint);
        ACanvas.DrawLine(PointF(Pt.X + 6, Pt.Y), PointF(Pt.X + 20, Pt.Y), Paint);
        ACanvas.DrawLine(PointF(Pt.X, Pt.Y - 20), PointF(Pt.X, Pt.Y - 6), Paint);
        ACanvas.DrawLine(PointF(Pt.X, Pt.Y + 6), PointF(Pt.X, Pt.Y + 20), Paint);
        Paint.Style := TSkPaintStyle.Fill;
      end;
    end;
    Exit;
  end;

  // ---- Build/RTS: selection box + unit markers ------------------------------
  Selecting := False;
  SelRect := RectF(0, 0, 0, 0);
  FParamLock.Acquire;
  try
    Selecting := FSelectDrag;
    SelStart := PointF(FSelectX0, FSelectY0);
    SelEnd := PointF(FSelectX1, FSelectY1);
  finally
    FParamLock.Release;
  end;
  if Selecting then
  begin
    SelRect := TRectF.Create(SelStart, SelEnd);
    SelRect.NormalizeRect;
    Paint.Color := $5000FF00;
    Paint.Style := TSkPaintStyle.Fill;
    ACanvas.DrawRect(SelRect, Paint);
    Paint.Style := TSkPaintStyle.Stroke;
    Paint.StrokeWidth := 1.5;
    Paint.Color := $FF00FF00;
    ACanvas.DrawRect(SelRect, Paint);
    Paint.Style := TSkPaintStyle.Fill;
  end;

  SelCount := 0;
  for I := 0 to FGame.UnitCount - 1 do
  begin
    U := FGame.Units[I];
    if U.Dying then
      Continue;
    { The marker anchors at the sub-voxel PosY (a flying heli unit marks its
      real altitude; ground units keep PosY in sync with BaseY). }
    W3 := VoxelToWorld(Trunc(U.CX), Trunc(U.PosY) + U.FH, Trunc(U.CZ));
    Pt := WorldToView(W3);
    if (Pt.X < 0) or (Pt.Y < 0) then
      Continue;
    // live box select: mark everything inside the rubber band
    if Selecting and (not U.IsEnemy) then
      U.Selected := SelRect.Contains(Pt);
    // selection ring
    if U.Selected then
    begin
      Inc(SelCount);
      Paint.Style := TSkPaintStyle.Stroke;
      Paint.StrokeWidth := 1.6;
      Paint.Color := $FF00FF00;
      ACanvas.DrawCircle(Pt, 11, Paint);
      Paint.Style := TSkPaintStyle.Fill;
    end;
    // health bar = live voxels / voxels at spawn
    Paint.Color := $C0101418;
    ACanvas.DrawRect(RectF(Pt.X - 8, Pt.Y - 7, Pt.X + 8, Pt.Y - 4), Paint);
    if U.Total > 0 then
    begin
      if U.IsEnemy then
        Paint.Color := $FFFF5040
      else
        Paint.Color := $FF3CD96A;
      ACanvas.DrawRect(RectF(Pt.X - 8, Pt.Y - 7, Pt.X - 8 + 16 * (U.Alive / U.Total), Pt.Y - 4), Paint);
    end;
    { BURIED status tag over a stuck tank - the player sees immediately why
      it does not drive and that catlings must dig it out. }
    if U.Buried then
    begin
      Paint.Color := $FFE8B050;
      ACanvas.DrawSimpleText('BURIED',
        Pt.X - 20, Pt.Y + 12, SmallFont2, Paint);
    end;
  end;

  // ---- attack target markers of the selected units (Shoot orders) -------
  // A red crosshair is drawn on every unit an own unit is explicitly
  // hunting, so the attack order stays visible after the click.
  for I := 0 to FGame.UnitCount - 1 do
  begin
    U := FGame.Units[I];
    if U.Dying or U.IsEnemy or (U.TargetID = 0) then
      Continue;
    T := FGame.UnitBySerial(U.TargetID);
    if T = nil then
      Continue;
    W3 := VoxelToWorld(Trunc(T.CX), T.BaseY + T.FH, Trunc(T.CZ));
    Pt := WorldToView(W3);
    if (Pt.X < 0) or (Pt.Y < 0) then
      Continue;
    Paint.Style := TSkPaintStyle.Stroke;
    Paint.StrokeWidth := 1.6;
    Paint.Color := $FFFF4040;
    ACanvas.DrawCircle(Pt, 13, Paint);
    ACanvas.DrawLine(PointF(Pt.X - 18, Pt.Y), PointF(Pt.X - 8, Pt.Y), Paint);
    ACanvas.DrawLine(PointF(Pt.X + 8, Pt.Y), PointF(Pt.X + 18, Pt.Y), Paint);
    ACanvas.DrawLine(PointF(Pt.X, Pt.Y - 18), PointF(Pt.X, Pt.Y - 8), Paint);
    ACanvas.DrawLine(PointF(Pt.X, Pt.Y + 8), PointF(Pt.X, Pt.Y + 18), Paint);
    Paint.Style := TSkPaintStyle.Fill;
  end;

  FParamLock.Acquire;
  try
    FSharedSelCount := SelCount;
  finally
    FParamLock.Release;
  end;
end;
end.
