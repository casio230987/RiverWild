/**
 * RIVERWILD WebGL2 Rendering & Simulation Engine.
 *
 * Runs entirely outside React. Implements the exact multi-pass WebGL2 pipeline:
 *   1. Texel-snapped Directional Sun Shadow Pass (terrain + alpha-tested canopy)
 *   2. Opaque Scene Pass (sky + terrain + instanced vegetation -> opaqueTarget w/ DepthTexture)
 *   3. WebGL2 Blit opaqueTarget -> finalTarget + River Water Composition reading detached opaqueTarget
 *   4. Reduced-Resolution Depth-Aware Volumetric Single-Scattering God Rays Pass (finalDepth + sunShadow)
 *   5. Bilateral Depth-Aware Upsample + Subtle Bloom + Restrained Tropical Grading + ACES Filmic Output
 */

import * as THREE from 'three';
import { CHUNK_SIZE, DEFAULT_SEED, getSideLakeBasin, hashSeed, sampleRiverAtZ } from '../world/math';
import { MACRO_CHUNK_SIZE } from '../world/chunkWorker';
import { createTerrainTextureSet, type TerrainTextureSet } from '../world/terrainTextures';
import { createVegetationGeometrySet, type VegetationGeometrySet } from '../world/vegetationGeometry';
import { createBoulderGeometrySet, type BoulderGeometrySet } from '../world/boulderGeometry';
import { ChunkStreamer } from './chunkStreamer';
import { LakesideNpcSystem } from './lakesideNpcSystem';
import { RiverLifeSystem } from './riverLifeSystem';
import {
  createEmptyInputState,
  createInitialFlightState,
  setFlightMode,
  stepFlightController,
  type FlightControllerState,
  type FlightMode,
  type ManualInputState,
} from './flightController';
import {
  AdaptiveQualityManager,
  type QualityConfig,
  type QualityPreset,
  type QualityTier,
} from './qualityManager';
import {
  clampDofIntensity,
  DEFAULT_DOF_ENABLED,
  DEFAULT_DOF_INTENSITY,
} from './dofMath';
import {
  createAutoFocusMaterial,
  createBoulderMaterial,
  createBoulderShadowMaterial,
  createCompositeMaterial,
  createDirectRiverMaterial,
  createDofMaterial,
  createFoliageMaterial,
  createFoliageShadowMaterial,
  createOpaqueCopyMaterial,
  createRiverMaterial,
  createSharedLightingUniforms,
  createSkyMaterial,
  createTerrainMaterial,
  createTerrainShadowMaterial,
  createVolumetricMaterial,
  DEFAULT_GOD_RAY_INTENSITY,
  clampGodRayIntensity,
  toneModeToUniform,
  type SharedLightingUniforms,
  type ToneMode,
} from './shaders';
import { shouldUseDirectWaterPipeline } from './waterDepthMath';

export type { ToneMode } from './shaders';

export interface EngineDiagnostics {
  fps: number;
  avgFrameMs: number;
  p95FrameMs: number;
  cpuMs: number;
  gpuMs: number | null;
  renderWidth: number;
  renderHeight: number;
  renderScale: number;
  activeTier: QualityTier;
  qualityPreset: QualityPreset;
  targetFps: 30 | 60;
  maxLod: boolean;
  toneMode: ToneMode;
  godRayIntensity: number;
  dofEnabled: boolean;
  dofIntensity: number;
  vegetationEnabled: boolean;
  detailLodCounts: [number, number, number];
  hdrEnabled: boolean;
  isSoftwareGl: boolean;
  gpuRenderer: string;
  drawCalls: number;
  triangles: number;
  visibleInstances: number;
  activeChunks: number;
  maxCachedChunks: number;
  queueLength: number;
  worldX: number;
  worldY: number;
  worldZ: number;
  speed: number;
  flightMode: FlightMode;
  originShifts: number;
  pointerLocked: boolean;
  slowingForStreaming: boolean;
  seed: string;
  floraDensity: number;
  fishDensity: number;
  activeFloraInstances: number;
  activeFishCount: number;
  waterMode: 'direct' | 'refracted';
}

export interface RiverwildEngineCallbacks {
  onStatusChange?: (status: 'ready' | 'no-webgl2' | 'context-lost') => void;
  onDiagnostics?: (diag: EngineDiagnostics) => void;
  onModeChange?: (mode: FlightMode) => void;
  onSpeedChange?: (speed: number) => void;
  onPointerLockChange?: (locked: boolean) => void;
}

// WebGL2 EXT_disjoint_timer_query_webgl2 interface
interface DisjointTimerExt {
  TIME_ELAPSED_EXT: number;
  GPU_DISJOINT_EXT: number;
}

const _camEuler = new THREE.Euler(0, 0, 0, 'YXZ');
const _sunPos = new THREE.Vector3();
const _sunTarget = new THREE.Vector3();
const _sunRight = new THREE.Vector3();
const _sunUp = new THREE.Vector3();
const _sunForward = new THREE.Vector3();
const _invProj = new THREE.Matrix4();
const _invView = new THREE.Matrix4();
const _sunViewProj = new THREE.Matrix4();

function detectSoftwareWebGL(): { supported: boolean; isSoftwareGl: boolean; gpuRenderer: string } {
  const probeCanvas = document.createElement('canvas');
  const gl = probeCanvas.getContext('webgl2');
  if (!gl) {
    return { supported: false, isSoftwareGl: false, gpuRenderer: 'Unavailable' };
  }
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
  const gpu = String(gl.getParameter(param) || 'WebGL2');
  gl.getExtension('WEBGL_lose_context')?.loseContext();
  const isSoftwareGl = /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  return { supported: true, isSoftwareGl, gpuRenderer: gpu };
}

function probeHalfFloatDepthFboSupport(gl: WebGL2RenderingContext): boolean {
  // Three.js WebGL2 HalfFloatType uses RGBA16F which requires color-buffer float/half-float rendering support.
  const hasExt =
    !!gl.getExtension('EXT_color_buffer_float') ||
    !!gl.getExtension('EXT_color_buffer_half_float');
  if (!hasExt) return false;

  // Drain any prior GL error state before probing
  while (gl.getError() !== gl.NO_ERROR) {
    // noop
  }

  const fbo = gl.createFramebuffer();
  const colorTex = gl.createTexture();
  const depthTex = gl.createTexture();
  if (!fbo || !colorTex || !depthTex) {
    if (fbo) gl.deleteFramebuffer(fbo);
    if (colorTex) gl.deleteTexture(colorTex);
    if (depthTex) gl.deleteTexture(depthTex);
    return false;
  }

  let complete = false;
  try {
    gl.bindTexture(gl.TEXTURE_2D, colorTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, 4, 4, 0, gl.RGBA, gl.HALF_FLOAT, null);

    gl.bindTexture(gl.TEXTURE_2D, depthTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.DEPTH_COMPONENT24,
      4,
      4,
      0,
      gl.DEPTH_COMPONENT,
      gl.UNSIGNED_INT,
      null,
    );

    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, colorTex, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, depthTex, 0);

    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    const err = gl.getError();
    complete = status === gl.FRAMEBUFFER_COMPLETE && err === gl.NO_ERROR;
  } finally {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.deleteFramebuffer(fbo);
    gl.deleteTexture(colorTex);
    gl.deleteTexture(depthTex);
  }
  return complete;
}

function createSceneRenderTarget(
  width: number,
  height: number,
  colorType: THREE.TextureDataType,
): THREE.WebGLRenderTarget {
  const depthTexture = new THREE.DepthTexture(width, height, THREE.UnsignedIntType);
  depthTexture.format = THREE.DepthFormat;
  depthTexture.minFilter = THREE.NearestFilter;
  depthTexture.magFilter = THREE.NearestFilter;
  depthTexture.generateMipmaps = false;

  const rt = new THREE.WebGLRenderTarget(width, height, {
    type: colorType,
    format: THREE.RGBAFormat,
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    depthBuffer: true,
    stencilBuffer: false,
    samples: 0,
  });
  rt.depthTexture = depthTexture;
  return rt;
}

function createShadowRenderTarget(size: number): THREE.WebGLRenderTarget {
  const depthTexture = new THREE.DepthTexture(size, size, THREE.UnsignedIntType);
  depthTexture.format = THREE.DepthFormat;
  depthTexture.minFilter = THREE.NearestFilter;
  depthTexture.magFilter = THREE.NearestFilter;
  depthTexture.generateMipmaps = false;

  const rt = new THREE.WebGLRenderTarget(size, size, {
    type: THREE.UnsignedByteType,
    format: THREE.RGBAFormat,
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    depthBuffer: true,
    stencilBuffer: false,
    samples: 0,
  });
  rt.depthTexture = depthTexture;
  return rt;
}

export class RiverwildEngine {
  private container: HTMLElement;
  private callbacks: RiverwildEngineCallbacks;

  private renderer!: THREE.WebGLRenderer;
  private gl!: WebGL2RenderingContext;
  private isSoftwareGl = false;
  private gpuRenderer = '';
  private useDirectWater = false;
  private hdrEnabled = false;
  private sceneColorType: THREE.TextureDataType = THREE.UnsignedByteType;

  private camera!: THREE.PerspectiveCamera;
  private sunShadowCamera!: THREE.OrthographicCamera;
  private mountainShadowCamera!: THREE.OrthographicCamera;

  private opaqueScene!: THREE.Scene;
  private riverScene!: THREE.Scene;
  private opaqueChunkGroup!: THREE.Group;
  private riverChunkGroup!: THREE.Group;
  private skyMesh!: THREE.Mesh;

  private postSceneCopy: THREE.Scene | null = null;
  private postSceneVol!: THREE.Scene;
  private postSceneAutoFocus!: THREE.Scene;
  private postSceneDof!: THREE.Scene;
  private postSceneComposite!: THREE.Scene;
  private postCamera!: THREE.OrthographicCamera;
  private postQuadGeo!: THREE.PlaneGeometry;

  private sharedUniforms!: SharedLightingUniforms;
  private skyMaterial!: THREE.ShaderMaterial;
  private terrainMaterial!: THREE.ShaderMaterial;
  private macroTerrainMaterial!: THREE.ShaderMaterial;
  private terrainShadowMaterial!: THREE.ShaderMaterial;
  private foliageMaterial!: THREE.ShaderMaterial;
  private foliageShadowMaterial!: THREE.ShaderMaterial;
  private boulderMaterial!: THREE.ShaderMaterial;
  private boulderShadowMaterial!: THREE.ShaderMaterial;
  private opaqueCopyMaterial: THREE.ShaderMaterial | null = null;
  private riverMaterial!: THREE.ShaderMaterial;
  private macroRiverMaterial!: THREE.ShaderMaterial;
  private volumetricMaterial!: THREE.ShaderMaterial;
  private autofocusMaterial!: THREE.ShaderMaterial;
  private dofMaterial!: THREE.ShaderMaterial;
  private compositeMaterial!: THREE.ShaderMaterial;

  private terrainTextures!: TerrainTextureSet;
  private vegGeos!: VegetationGeometrySet;
  private boulderGeos!: BoulderGeometrySet;
  private streamer!: ChunkStreamer;
  private riverLife!: RiverLifeSystem;
  private lakesideNpc!: LakesideNpcSystem;

  private shadowTarget!: THREE.WebGLRenderTarget;
  private mountainShadowTarget!: THREE.WebGLRenderTarget;
  private opaqueTarget: THREE.WebGLRenderTarget | null = null;
  private finalTarget!: THREE.WebGLRenderTarget;
  private volTarget!: THREE.WebGLRenderTarget;
  private dofTarget!: THREE.WebGLRenderTarget;
  private autofocusTargets: [THREE.WebGLRenderTarget, THREE.WebGLRenderTarget] | null = null;
  private autofocusReadIdx = 0;
  private resetAutoFocus = true;

  private currentShadowSize = 0;
  private currentMountainShadowSize = 0;
  private currentRenderWidth = 0;
  private currentRenderHeight = 0;
  private currentVolWidth = 0;
  private currentVolHeight = 0;
  private currentDofWidth = 0;
  private currentDofHeight = 0;

  private seedStr: string;
  private seedNum: number;
  private flightState: FlightControllerState;
  private manualInput: ManualInputState = createEmptyInputState();
  private qualityManager!: AdaptiveQualityManager;
  private toneMode: ToneMode = 'crysis';
  private godRayIntensity: number = DEFAULT_GOD_RAY_INTENSITY;
  private dofEnabled: boolean = DEFAULT_DOF_ENABLED;
  private dofIntensity: number = DEFAULT_DOF_INTENSITY;

  // Async GPU timing via EXT_disjoint_timer_query_webgl2
  private timerExt: DisjointTimerExt | null = null;
  private pendingQueries: WebGLQuery[] = [];
  private latestGpuMs: number | null = null;

  // Loop & lifecycle
  private running = false;
  private pausedByVisibility = false;
  private contextLost = false;
  private frameHandle = 0;
  private isTimeoutHandle = false;
  private lastTimestamp = 0;
  private simTime = 0;
  private frameIndex = 0;
  private lastDiagEmit = 0;

  // Pointer lock & drag-to-look state
  private pointerLocked = false;
  private isDraggingLook = false;
  private pointerDownX = 0;
  private pointerDownY = 0;
  private pointerDraggedDist = 0;
  private lastPointerX = 0;
  private lastPointerY = 0;

  // Bound event listeners for clean disposal
  private boundHandlers: Array<() => void> = [];

  constructor(
    container: HTMLElement,
    initialSeed: string,
    callbacks: RiverwildEngineCallbacks = {},
  ) {
    this.container = container;
    this.callbacks = callbacks;
    this.seedStr = initialSeed.trim() || DEFAULT_SEED;
    this.seedNum = hashSeed(this.seedStr);
    this.flightState = createInitialFlightState(this.seedNum);

    const probe = detectSoftwareWebGL();
    if (!probe.supported) {
      this.callbacks.onStatusChange?.('no-webgl2');
      return;
    }

    this.isSoftwareGl = probe.isSoftwareGl;
    this.gpuRenderer = probe.gpuRenderer;
    const urlParams = new URLSearchParams(window.location.search);
    const forceDirect = urlParams.get('water') === 'direct';
    this.useDirectWater = shouldUseDirectWaterPipeline({
      gpuRenderer: this.gpuRenderer,
      userAgent: navigator.userAgent || '',
      hasCoarsePointer: Boolean(window.matchMedia?.('(pointer: coarse)').matches),
      maxTouchPoints: navigator.maxTouchPoints || 0,
      forceDirect,
    });
    this.qualityManager = new AdaptiveQualityManager(this.isSoftwareGl);

    this.initWebGL();
    this.initSceneAndShaders();
    this.allocateRenderTargets(this.qualityManager.getEffectiveConfig());
    this.attachEvents();
    this.exposeDebugBridge();

    this.callbacks.onStatusChange?.('ready');
    this.start();
  }

  private initWebGL(): void {
    const canvas = document.createElement('canvas');
    canvas.style.width = '100%';
    canvas.style.height = '100%';
    canvas.style.display = 'block';
    canvas.dataset.testid = 'riverwild-canvas';
    this.container.appendChild(canvas);

    const gl = canvas.getContext('webgl2', {
      antialias: false, // Post-process pipeline renders to offscreen FBOs
      alpha: false,
      depth: true,
      stencil: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
    });

    if (!gl) {
      this.callbacks.onStatusChange?.('no-webgl2');
      throw new Error('WebGL2 context creation failed');
    }
    this.gl = gl;

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      context: gl,
      antialias: false,
      powerPreference: 'high-performance',
    });
    this.renderer.autoClear = false;
    this.renderer.shadowMap.enabled = false; // We manage our own texel-snapped sun shadow pass
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NoToneMapping; // Handled in our ACES Filmic composite pass

    // Verify actual RGBA16F + DEPTH_COMPONENT24 FBO completeness (mobile GPUs may expose extensions inconsistently)
    this.hdrEnabled = !this.isSoftwareGl && probeHalfFloatDepthFboSupport(gl);
    this.sceneColorType = this.hdrEnabled ? THREE.HalfFloatType : THREE.UnsignedByteType;

    // Optional async GPU timer extension (never synchronous readback)
    if (!this.isSoftwareGl) {
      this.timerExt = gl.getExtension('EXT_disjoint_timer_query_webgl2') as DisjointTimerExt | null;
    }

    const dpr = this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2);
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(
      Math.max(1, this.container.clientWidth),
      Math.max(1, this.container.clientHeight),
      false,
    );
  }

  private initSceneAndShaders(): void {
    const aspect =
      Math.max(1, this.container.clientWidth) / Math.max(1, this.container.clientHeight);
    this.camera = new THREE.PerspectiveCamera(58, aspect, 0.4, 8500);
    this.sunShadowCamera = new THREE.OrthographicCamera(-240, 240, 240, -240, 10, 1650);
    this.mountainShadowCamera = new THREE.OrthographicCamera(-1750, 1750, 1750, -1750, 50, 3900);

    this.opaqueScene = new THREE.Scene();
    this.riverScene = new THREE.Scene();

    this.opaqueChunkGroup = new THREE.Group();
    this.riverChunkGroup = new THREE.Group();
    this.opaqueScene.add(this.opaqueChunkGroup);
    this.riverScene.add(this.riverChunkGroup);

    this.sharedUniforms = createSharedLightingUniforms();

    // Sky dome (sized for 5x distant mountain ranges)
    this.skyMaterial = createSkyMaterial(this.sharedUniforms);
    const skyGeo = new THREE.SphereGeometry(6500, 28, 18);
    this.skyMesh = new THREE.Mesh(skyGeo, this.skyMaterial);
    this.skyMesh.frustumCulled = false;
    this.opaqueScene.add(this.skyMesh);

    // Terrain PBR textures, botanical vegetation & sculpted granite boulder geometry/materials
    const maxAniso = this.renderer.capabilities.getMaxAnisotropy();
    this.terrainTextures = createTerrainTextureSet(maxAniso);
    this.vegGeos = createVegetationGeometrySet(maxAniso);
    this.boulderGeos = createBoulderGeometrySet();

    this.terrainMaterial = createTerrainMaterial(this.sharedUniforms, this.terrainTextures, false);
    this.macroTerrainMaterial = createTerrainMaterial(this.sharedUniforms, this.terrainTextures, true);
    this.terrainShadowMaterial = createTerrainShadowMaterial();
    this.foliageMaterial = createFoliageMaterial(
      this.sharedUniforms,
      this.vegGeos.foliageAtlas,
      this.vegGeos.barkTexture,
    );
    this.foliageShadowMaterial = createFoliageShadowMaterial(
      this.sharedUniforms,
      this.vegGeos.foliageAtlas,
    );
    this.boulderMaterial = createBoulderMaterial(this.sharedUniforms, this.terrainTextures);
    this.boulderShadowMaterial = createBoulderShadowMaterial();
    if (this.useDirectWater) {
      this.riverMaterial = createDirectRiverMaterial(this.sharedUniforms, false);
      this.macroRiverMaterial = createDirectRiverMaterial(this.sharedUniforms, true);
    } else {
      this.riverMaterial = createRiverMaterial(this.sharedUniforms, false);
      this.macroRiverMaterial = createRiverMaterial(this.sharedUniforms, true);
    }

    // Full-screen post-processing scenes
    this.postCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.postQuadGeo = new THREE.PlaneGeometry(2, 2);

    if (!this.useDirectWater) {
      this.opaqueCopyMaterial = createOpaqueCopyMaterial();
      const copyQuad = new THREE.Mesh(this.postQuadGeo, this.opaqueCopyMaterial);
      copyQuad.frustumCulled = false;
      this.postSceneCopy = new THREE.Scene();
      this.postSceneCopy.add(copyQuad);
    }

    this.volumetricMaterial = createVolumetricMaterial(this.sharedUniforms);
    this.postSceneVol = new THREE.Scene();
    this.postSceneVol.add(new THREE.Mesh(this.postQuadGeo, this.volumetricMaterial));

    this.autofocusMaterial = createAutoFocusMaterial();
    this.postSceneAutoFocus = new THREE.Scene();
    this.postSceneAutoFocus.add(new THREE.Mesh(this.postQuadGeo, this.autofocusMaterial));

    this.dofMaterial = createDofMaterial();
    this.postSceneDof = new THREE.Scene();
    this.postSceneDof.add(new THREE.Mesh(this.postQuadGeo, this.dofMaterial));

    this.compositeMaterial = createCompositeMaterial();
    this.postSceneComposite = new THREE.Scene();
    this.postSceneComposite.add(new THREE.Mesh(this.postQuadGeo, this.compositeMaterial));

    // Endless dual-layer chunk streamer
    this.streamer = new ChunkStreamer(
      this.opaqueChunkGroup,
      this.riverChunkGroup,
      this.terrainMaterial,
      this.macroTerrainMaterial,
      this.foliageMaterial,
      this.boulderMaterial,
      this.riverMaterial,
      this.macroRiverMaterial,
      this.vegGeos,
      this.boulderGeos,
      this.seedNum,
      this.isSoftwareGl,
      this.sharedUniforms,
    );

    // Drifting leaves/water plants (on water surface) & 3 independent freshwater fish species (underwater)
    this.riverLife = new RiverLifeSystem(
      this.opaqueChunkGroup,
      this.riverChunkGroup,
      this.sharedUniforms,
      this.seedNum,
      maxAniso,
      this.isSoftwareGl,
    );

    // Lakeside Maiden NPC in traditional historical silk attire anchored to Side Lake 0 shore
    this.lakesideNpc = new LakesideNpcSystem(
      this.opaqueChunkGroup,
      this.sharedUniforms,
      this.seedNum,
      maxAniso,
    );
  }

  private allocateRenderTargets(cfg: QualityConfig): void {
    const cssW = Math.max(1, this.container.clientWidth);
    const cssH = Math.max(1, this.container.clientHeight);
    const dpr = this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2);

    const targetW = Math.max(320, Math.round(cssW * dpr * cfg.renderScale));
    const targetH = Math.max(180, Math.round(cssH * dpr * cfg.renderScale));
    const volW = Math.max(160, Math.round(targetW * cfg.volumetricScale));
    const volH = Math.max(90, Math.round(targetH * cfg.volumetricScale));

    if (this.currentShadowSize !== cfg.shadowMapSize || !this.shadowTarget) {
      this.shadowTarget?.dispose();
      this.shadowTarget = createShadowRenderTarget(cfg.shadowMapSize);
      this.currentShadowSize = cfg.shadowMapSize;
      this.sharedUniforms.uSunShadowMap.value = this.shadowTarget.depthTexture;
      this.sharedUniforms.uShadowMapSize.value = cfg.shadowMapSize;
    }

    const mountainShadowSize = this.isSoftwareGl ? 512 : 1024;
    if (this.currentMountainShadowSize !== mountainShadowSize || !this.mountainShadowTarget) {
      this.mountainShadowTarget?.dispose();
      this.mountainShadowTarget = createShadowRenderTarget(mountainShadowSize);
      this.currentMountainShadowSize = mountainShadowSize;
      this.sharedUniforms.uMountainShadowMap.value = this.mountainShadowTarget.depthTexture;
      this.sharedUniforms.uMountainShadowMapSize.value = mountainShadowSize;
    }

    if (
      targetW !== this.currentRenderWidth ||
      targetH !== this.currentRenderHeight ||
      !this.finalTarget
    ) {
      this.opaqueTarget?.dispose();
      this.opaqueTarget = null;
      this.finalTarget?.dispose();

      this.finalTarget = createSceneRenderTarget(targetW, targetH, this.sceneColorType);
      this.currentRenderWidth = targetW;
      this.currentRenderHeight = targetH;

      this.renderer.setRenderTarget(this.finalTarget);
      this.renderer.clear(true, true, false);

      if (!this.useDirectWater) {
        this.opaqueTarget = createSceneRenderTarget(targetW, targetH, this.sceneColorType);
        this.renderer.setRenderTarget(this.opaqueTarget);
        this.renderer.clear(true, true, false);

        if (this.opaqueCopyMaterial) {
          this.opaqueCopyMaterial.uniforms.tSourceColor.value = this.opaqueTarget.texture;
          this.opaqueCopyMaterial.uniforms.tSourceDepth.value = this.opaqueTarget.depthTexture;
        }

        this.riverMaterial.uniforms.tSceneColor.value = this.opaqueTarget.texture;
        this.riverMaterial.uniforms.tSceneDepth.value = this.opaqueTarget.depthTexture;
        this.riverMaterial.uniforms.uResolution.value.set(targetW, targetH);

        this.macroRiverMaterial.uniforms.tSceneColor.value = this.opaqueTarget.texture;
        this.macroRiverMaterial.uniforms.tSceneDepth.value = this.opaqueTarget.depthTexture;
        this.macroRiverMaterial.uniforms.uResolution.value.set(targetW, targetH);
      }
      this.renderer.setRenderTarget(null);

      this.volumetricMaterial.uniforms.tFinalDepth.value = this.finalTarget.depthTexture;
      this.autofocusMaterial.uniforms.tFinalDepth.value = this.finalTarget.depthTexture;
      this.dofMaterial.uniforms.tSceneColor.value = this.finalTarget.texture;
      this.dofMaterial.uniforms.tFinalDepth.value = this.finalTarget.depthTexture;
      this.compositeMaterial.uniforms.tSceneColor.value = this.finalTarget.texture;
      this.compositeMaterial.uniforms.tFinalDepth.value = this.finalTarget.depthTexture;
      this.compositeMaterial.uniforms.uResolution.value.set(targetW, targetH);
    }

    if (volW !== this.currentVolWidth || volH !== this.currentVolHeight || !this.volTarget) {
      this.volTarget?.dispose();
      this.volTarget = new THREE.WebGLRenderTarget(volW, volH, {
        type: this.sceneColorType,
        format: THREE.RGBAFormat,
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
        depthBuffer: false,
        stencilBuffer: false,
      });
      this.currentVolWidth = volW;
      this.currentVolHeight = volH;

      this.compositeMaterial.uniforms.tVolumetric.value = this.volTarget.texture;
      this.compositeMaterial.uniforms.uVolResolution.value.set(volW, volH);
    }

    const dofW = Math.max(160, Math.round(targetW * 0.5));
    const dofH = Math.max(90, Math.round(targetH * 0.5));
    if (dofW !== this.currentDofWidth || dofH !== this.currentDofHeight || !this.dofTarget) {
      this.dofTarget?.dispose();
      this.dofTarget = new THREE.WebGLRenderTarget(dofW, dofH, {
        type: this.sceneColorType,
        format: THREE.RGBAFormat,
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
        depthBuffer: false,
        stencilBuffer: false,
      });
      this.currentDofWidth = dofW;
      this.currentDofHeight = dofH;

      this.dofMaterial.uniforms.uDofResolution.value.set(dofW, dofH);
      this.compositeMaterial.uniforms.tDofBlur.value = this.dofTarget.texture;
      this.compositeMaterial.uniforms.uDofResolution.value.set(dofW, dofH);
    }

    if (!this.autofocusTargets) {
      const makeFocusTarget = () =>
        new THREE.WebGLRenderTarget(1, 1, {
          type: THREE.UnsignedByteType,
          format: THREE.RGBAFormat,
          minFilter: THREE.NearestFilter,
          magFilter: THREE.NearestFilter,
          depthBuffer: false,
          stencilBuffer: false,
        });
      this.autofocusTargets = [makeFocusTarget(), makeFocusTarget()];
      this.autofocusReadIdx = 0;
      this.resetAutoFocus = true;
      for (const rt of this.autofocusTargets) {
        this.renderer.setRenderTarget(rt);
        this.renderer.clear(true, false, false);
      }
      this.renderer.setRenderTarget(null);
      this.dofMaterial.uniforms.tFocus.value = this.autofocusTargets[0].texture;
      this.compositeMaterial.uniforms.tFocus.value = this.autofocusTargets[0].texture;
    }
  }

  private updateSunShadowCamera(cfg: QualityConfig): void {
    const sunDir = this.sharedUniforms.uSunDir.value;
    const radius = cfg.shadowRadius;
    const shadowSize = cfg.shadowMapSize;

    // Anchor shadow frustum slightly ahead of camera so visible valley & canopy get full shadow resolution
    const forwardX = -Math.sin(this.flightState.yaw);
    const forwardZ = -Math.cos(this.flightState.yaw);
    const anchorDist = radius * 0.42;

    _sunTarget.set(
      this.camera.position.x + forwardX * anchorDist,
      Math.max(0, this.camera.position.y - 24),
      this.camera.position.z + forwardZ * anchorDist,
    );

    // Build stable orthonormal sun basis and snap target to shadow texel grid to prevent shimmer!
    _sunForward.copy(sunDir).normalize();
    _sunRight.crossVectors(THREE.Object3D.DEFAULT_UP, _sunForward).normalize();
    _sunUp.crossVectors(_sunForward, _sunRight).normalize();

    const worldUnitsPerTexel = (radius * 2) / shadowSize;
    const rx = Math.floor(_sunTarget.dot(_sunRight) / worldUnitsPerTexel) * worldUnitsPerTexel;
    const ry = Math.floor(_sunTarget.dot(_sunUp) / worldUnitsPerTexel) * worldUnitsPerTexel;
    const rz = _sunTarget.dot(_sunForward);

    _sunTarget
      .set(0, 0, 0)
      .addScaledVector(_sunRight, rx)
      .addScaledVector(_sunUp, ry)
      .addScaledVector(_sunForward, rz);

    _sunPos.copy(_sunTarget).addScaledVector(_sunForward, 760);

    this.sunShadowCamera.left = -radius;
    this.sunShadowCamera.right = radius;
    this.sunShadowCamera.top = radius;
    this.sunShadowCamera.bottom = -radius;
    this.sunShadowCamera.near = 10;
    this.sunShadowCamera.far = 1620;
    this.sunShadowCamera.position.copy(_sunPos);
    this.sunShadowCamera.lookAt(_sunTarget);
    this.sunShadowCamera.updateProjectionMatrix();
    this.sunShadowCamera.updateMatrixWorld(true);

    _sunViewProj.multiplyMatrices(
      this.sunShadowCamera.projectionMatrix,
      this.sunShadowCamera.matrixWorldInverse,
    );
    this.sharedUniforms.uSunShadowMatrix.value.copy(_sunViewProj);
  }

  /**
   * Broad texel-snapped orthographic shadow camera (+/-1.75 km, 2.9 km sunward pull)
   * so tall distant mountain chains cast accurate terrain shadows and block volumetric god rays!
   */
  private updateMountainShadowCamera(): { anchorX: number; anchorZ: number; radius: number } {
    const sunDir = this.sharedUniforms.uSunDir.value;
    const radius = 1750;
    const shadowSize = this.currentMountainShadowSize || 512;

    const forwardX = -Math.sin(this.flightState.yaw);
    const forwardZ = -Math.cos(this.flightState.yaw);
    const anchorDist = 380;
    const anchorX = this.camera.position.x + forwardX * anchorDist;
    const anchorZ = this.camera.position.z + forwardZ * anchorDist;

    _sunTarget.set(anchorX, Math.max(20, this.camera.position.y * 0.5), anchorZ);

    _sunForward.copy(sunDir).normalize();
    _sunRight.crossVectors(THREE.Object3D.DEFAULT_UP, _sunForward).normalize();
    _sunUp.crossVectors(_sunForward, _sunRight).normalize();

    const worldUnitsPerTexel = (radius * 2) / shadowSize;
    const rx = Math.floor(_sunTarget.dot(_sunRight) / worldUnitsPerTexel) * worldUnitsPerTexel;
    const ry = Math.floor(_sunTarget.dot(_sunUp) / worldUnitsPerTexel) * worldUnitsPerTexel;
    const rz = _sunTarget.dot(_sunForward);

    _sunTarget
      .set(0, 0, 0)
      .addScaledVector(_sunRight, rx)
      .addScaledVector(_sunUp, ry)
      .addScaledVector(_sunForward, rz);

    // Pull 1.95 km sunward with tight 50..3900m depth range for crisp ridge shadow occlusion
    _sunPos.copy(_sunTarget).addScaledVector(_sunForward, 1950);

    this.mountainShadowCamera.left = -radius;
    this.mountainShadowCamera.right = radius;
    this.mountainShadowCamera.top = radius;
    this.mountainShadowCamera.bottom = -radius;
    this.mountainShadowCamera.near = 50;
    this.mountainShadowCamera.far = 3900;
    this.mountainShadowCamera.position.copy(_sunPos);
    this.mountainShadowCamera.lookAt(_sunTarget);
    this.mountainShadowCamera.updateProjectionMatrix();
    this.mountainShadowCamera.updateMatrixWorld(true);

    _sunViewProj.multiplyMatrices(
      this.mountainShadowCamera.projectionMatrix,
      this.mountainShadowCamera.matrixWorldInverse,
    );
    this.sharedUniforms.uMountainShadowMatrix.value.copy(_sunViewProj);
    return { anchorX, anchorZ, radius };
  }

  private pollGpuQueries(): void {
    if (!this.timerExt || this.pendingQueries.length === 0) return;
    const gl = this.gl;

    const disjoint = gl.getParameter(this.timerExt.GPU_DISJOINT_EXT);
    while (this.pendingQueries.length > 0) {
      const q = this.pendingQueries[0];
      const available = gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE);
      if (!available) break;
      this.pendingQueries.shift();
      if (!disjoint) {
        const ns = gl.getQueryParameter(q, gl.QUERY_RESULT) as number;
        this.latestGpuMs = ns / 1_000_000;
      }
      gl.deleteQuery(q);
    }
  }

  private renderFrame(cfg: QualityConfig, dt: number): void {
    const gl = this.gl;
    const renderer = this.renderer;

    this.pollGpuQueries();

    // Begin async GPU timer query if supported and queue isn't deep
    let activeQuery: WebGLQuery | null = null;
    if (this.timerExt && this.pendingQueries.length < 4) {
      activeQuery = gl.createQuery();
      if (activeQuery) {
        gl.beginQuery(this.timerExt.TIME_ELAPSED_EXT, activeQuery);
      }
    }

    renderer.info.autoReset = false;
    renderer.info.reset();

    // Sync shared uniforms including 5x horizon dissolution distances
    this.sharedUniforms.uTime.value = this.simTime;
    this.sharedUniforms.uWorldOrigin.value.set(
      this.flightState.originOffset.x,
      this.flightState.originOffset.y,
      this.flightState.originOffset.z,
    );
    const macroSpan = cfg.macroRadiusChunks * MACRO_CHUNK_SIZE;
    this.sharedUniforms.uHorizonFadeStart.value = macroSpan * 0.56;
    this.sharedUniforms.uHorizonFadeEnd.value = macroSpan * 0.86;
    this.sharedUniforms.uDetailFadeDist.value = (cfg.viewRadiusChunks - 0.1) * CHUNK_SIZE;
    this.sharedUniforms.uMacroMinDist.value = this.streamer.getSafeMacroInnerRadius();

    // ------------------------------------------------------------------
    // PASS 1A: Near Texel-Snapped Sun Shadow Map (local terrain + instanced canopy)
    // ------------------------------------------------------------------
    this.updateSunShadowCamera(cfg);
    this.skyMesh.visible = false;
    this.riverLife.setFishVisible(false);
    this.lakesideNpc.setShadowPassMode('near-shadow');
    this.streamer.setShadowPassMode(
      true,
      this.terrainShadowMaterial,
      this.foliageShadowMaterial,
      this.boulderShadowMaterial,
      this.camera.position.x,
      this.camera.position.z,
      cfg.shadowRadius,
    );

    renderer.setRenderTarget(this.shadowTarget);
    renderer.clear(true, true, false);
    renderer.render(this.opaqueScene, this.sunShadowCamera);

    // ------------------------------------------------------------------
    // PASS 1B: Broad Mountain-Scale Shadow Map (+/-1.75 km terrain-only)
    // Ensures solid mountains cast valley-wide shadows & block volumetric god rays
    // ------------------------------------------------------------------
    const mShadow = this.updateMountainShadowCamera();
    this.lakesideNpc.setShadowPassMode('hidden');
    this.streamer.setMountainShadowPassMode(
      true,
      this.terrainShadowMaterial,
      mShadow.anchorX,
      mShadow.anchorZ,
      mShadow.radius,
    );

    renderer.setRenderTarget(this.mountainShadowTarget);
    renderer.clear(true, true, false);
    renderer.render(this.opaqueScene, this.mountainShadowCamera);

    // Restore opaque scene materials & visibility cleanly for main Pass 2
    this.streamer.setMountainShadowPassMode(
      false,
      this.terrainShadowMaterial,
      mShadow.anchorX,
      mShadow.anchorZ,
      mShadow.radius,
    );
    this.lakesideNpc.setShadowPassMode('main');
    this.riverLife.setFishVisible(true);
    this.skyMesh.visible = true;

    if (this.useDirectWater) {
      // ------------------------------------------------------------------
      // PASS 2+3 (Mobile Single-FBO Direct Pipeline):
      // Renders opaque scene AND hardware-blended river water directly into finalTarget
      // in ONE render pass — zero FBO switch, zero depth copy, zero gl_FragDepth!
      // ------------------------------------------------------------------
      renderer.setRenderTarget(this.finalTarget);
      renderer.clear(true, true, false);
      renderer.render(this.opaqueScene, this.camera);
      renderer.render(this.riverScene, this.camera);
    } else {
      // ------------------------------------------------------------------
      // PASS 2: Sky & Opaque Geometry (terrain + instanced vegetation)
      // ------------------------------------------------------------------
      renderer.setRenderTarget(this.opaqueTarget);
      renderer.clear(true, true, false);
      renderer.render(this.opaqueScene, this.camera);

      // ------------------------------------------------------------------
      // PASS 3: Copy opaqueTarget (color + depth) -> finalTarget via standard
      // WebGL2 fullscreen shader pass, then composite River Water reading
      // detached opaqueTarget color & depth while drawing into finalTarget.
      // ------------------------------------------------------------------
      renderer.setRenderTarget(this.finalTarget);
      renderer.clear(true, true, false);
      if (this.postSceneCopy) {
        renderer.render(this.postSceneCopy, this.postCamera);
      }

      for (const rMat of [this.riverMaterial, this.macroRiverMaterial]) {
        rMat.uniforms.uCameraNear.value = this.camera.near;
        rMat.uniforms.uCameraFar.value = this.camera.far;
        rMat.uniforms.uProjMatrix.value.copy(this.camera.projectionMatrix);
        rMat.uniforms.uViewMatrix.value.copy(this.camera.matrixWorldInverse);
        rMat.uniforms.uEnableSSR.value = cfg.enableSSR ? 1.0 : 0.0;
      }

      // Do NOT clear color or depth here — preserve copied opaque scene & depth!
      renderer.render(this.riverScene, this.camera);
    }

    // ------------------------------------------------------------------
    // PASS 4: Reduced-Resolution Depth-Aware Volumetric Single Scattering
    // (Skipped completely in 'raw' tone mode so zero post-processing runs)
    // ------------------------------------------------------------------
    if (this.toneMode !== 'raw') {
      _invProj.copy(this.camera.projectionMatrix).invert();
      _invView.copy(this.camera.matrixWorld);
      this.volumetricMaterial.uniforms.uInvProjection.value.copy(_invProj);
      this.volumetricMaterial.uniforms.uInvView.value.copy(_invView);
      this.volumetricMaterial.uniforms.uCameraPos.value.copy(this.camera.position);
      this.volumetricMaterial.uniforms.uSteps.value = cfg.volumetricSteps;
      this.volumetricMaterial.uniforms.uJitterSeed.value = (this.frameIndex % 16) * 0.6180339;
      this.volumetricMaterial.uniforms.uRiverRefY.value = sampleRiverAtZ(
        this.flightState.worldPos.z,
        this.seedNum,
      ).waterLevel;

      renderer.setRenderTarget(this.volTarget);
      renderer.clear(true, false, false);
      renderer.render(this.postSceneVol, this.postCamera);
    }

    // ------------------------------------------------------------------
    // PASS 4B & 4C: 1x1 GPU Center-Nearest Autofocus + Half-Res Depth-Aware Bokeh DoF
    // (Completely skipped when DoF is toggled OFF for zero overhead)
    // ------------------------------------------------------------------
    let activeFocusTex: THREE.Texture | null = null;
    if (this.dofEnabled && this.autofocusTargets) {
      const readTarget = this.autofocusTargets[this.autofocusReadIdx];
      const writeIdx = 1 - this.autofocusReadIdx;
      const writeTarget = this.autofocusTargets[writeIdx];

      this.autofocusMaterial.uniforms.tPrevFocus.value = readTarget.texture;
      this.autofocusMaterial.uniforms.uAspect.value =
        this.currentRenderWidth / Math.max(1, this.currentRenderHeight);
      this.autofocusMaterial.uniforms.uCameraNear.value = this.camera.near;
      this.autofocusMaterial.uniforms.uCameraFar.value = this.camera.far;
      this.autofocusMaterial.uniforms.uDt.value = dt;
      this.autofocusMaterial.uniforms.uResetFocus.value = this.resetAutoFocus ? 1.0 : 0.0;

      renderer.setRenderTarget(writeTarget);
      renderer.render(this.postSceneAutoFocus, this.postCamera);

      this.autofocusReadIdx = writeIdx;
      this.resetAutoFocus = false;
      activeFocusTex = writeTarget.texture;

      this.dofMaterial.uniforms.tFocus.value = activeFocusTex;
      this.dofMaterial.uniforms.uCameraNear.value = this.camera.near;
      this.dofMaterial.uniforms.uCameraFar.value = this.camera.far;
      this.dofMaterial.uniforms.uDofIntensity.value = this.dofIntensity;
      this.dofMaterial.uniforms.uSampleCount.value =
        this.isSoftwareGl || cfg.tier === 'low' ? 20 : 28;

      renderer.setRenderTarget(this.dofTarget);
      renderer.render(this.postSceneDof, this.postCamera);
    }

    // ------------------------------------------------------------------
    // PASS 5: Bilateral Depth-Aware Upsample + Depth of Field + Bloom + Tone Mode Output
    // ------------------------------------------------------------------
    this.compositeMaterial.uniforms.uCameraNear.value = this.camera.near;
    this.compositeMaterial.uniforms.uCameraFar.value = this.camera.far;
    this.compositeMaterial.uniforms.uToneMode.value = toneModeToUniform(this.toneMode);
    this.compositeMaterial.uniforms.uGodRayIntensity.value = this.godRayIntensity;
    this.compositeMaterial.uniforms.uDofEnabled.value = this.dofEnabled ? 1.0 : 0.0;
    this.compositeMaterial.uniforms.uDofIntensity.value = this.dofIntensity;
    if (activeFocusTex) {
      this.compositeMaterial.uniforms.tFocus.value = activeFocusTex;
    }

    renderer.setRenderTarget(null);
    renderer.clear(true, true, false);
    renderer.render(this.postSceneComposite, this.postCamera);

    if (activeQuery && this.timerExt) {
      gl.endQuery(this.timerExt.TIME_ELAPSED_EXT);
      this.pendingQueries.push(activeQuery);
    }
  }

  private scheduleNextFrame(): void {
    if (!this.running || this.pausedByVisibility || this.contextLost) return;

    if (this.isSoftwareGl) {
      // Wait for SwiftShader CPU draw completion via WebGL2 fenceSync before scheduling next tick
      const gl = this.gl;
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (!this.running || this.pausedByVisibility || this.contextLost) {
          if (sync) gl.deleteSync(sync);
          return;
        }
        const status = sync ? gl.getSyncParameter(sync, gl.SYNC_STATUS) : gl.SIGNALED;
        if (status === gl.UNSIGNALED) {
          this.isTimeoutHandle = true;
          this.frameHandle = window.setTimeout(poll, 6);
        } else {
          if (sync) gl.deleteSync(sync);
          this.isTimeoutHandle = true;
          this.frameHandle = window.setTimeout(() => this.tick(performance.now()), 80);
        }
      };
      this.isTimeoutHandle = true;
      this.frameHandle = window.setTimeout(poll, 6);
    } else {
      this.isTimeoutHandle = false;
      this.frameHandle = requestAnimationFrame((ts) => this.tick(ts));
    }
  }

  private tick(now: number): void {
    if (!this.running || this.pausedByVisibility || this.contextLost) return;

    const cpuStart = performance.now();
    const rawFrameMs = this.lastTimestamp > 0 ? now - this.lastTimestamp : 16.67;
    this.lastTimestamp = now;
    const dt = Math.min(Math.max(rawFrameMs / 1000, 0.001), 0.1);
    this.simTime += dt;
    this.frameIndex++;

    // Advance flight controller with chunk-readiness lookahead
    const rebase = stepFlightController(
      this.flightState,
      this.manualInput,
      this.seedNum,
      dt,
      (wx, wz) => this.streamer.isChunkReadyAt(wx, wz),
    );
    // Reset per-frame look deltas after consumption
    this.manualInput.lookDeltaX = 0;
    this.manualInput.lookDeltaY = 0;

    if (rebase.rebased) {
      this.streamer.rebaseOrigin(
        this.flightState.originOffset.x,
        this.flightState.originOffset.z,
      );
    }

    // Update camera transform in floating-origin local coordinates
    this.camera.position.set(
      this.flightState.worldPos.x - this.flightState.originOffset.x,
      this.flightState.worldPos.y - this.flightState.originOffset.y,
      this.flightState.worldPos.z - this.flightState.originOffset.z,
    );
    _camEuler.set(this.flightState.pitch, this.flightState.yaw, this.flightState.roll, 'YXZ');
    this.camera.quaternion.setFromEuler(_camEuler);
    this.camera.updateMatrixWorld(true);

    // Subtle speed FOV kick
    const targetFov = 56 + Math.min(10, Math.max(0, (this.flightState.currentSpeed - 34) * 0.14));
    if (Math.abs(this.camera.fov - targetFov) > 0.05) {
      this.camera.fov += (targetFov - this.camera.fov) * (1 - Math.exp(-4 * dt));
      this.camera.updateProjectionMatrix();
    }

    const cfg = this.qualityManager.getEffectiveConfig();
    this.allocateRenderTargets(cfg);

    // Update dual-layer chunk streaming, worker dispatch, bounded uploads, birth fades, and frustum culling
    this.streamer.update(
      this.flightState.worldPos.x,
      this.flightState.worldPos.z,
      this.flightState.velocity.x,
      this.flightState.velocity.z,
      this.camera,
      cfg,
      dt,
    );

    // Update GPU-driven floating leaves/bèo & cohesive fish school streaming corridor (O(1), angle-independent)
    this.riverLife.update(this.flightState.worldPos.z);

    // Update Lakeside Maiden NPC floating-origin anchor & subtle living idle animation
    this.lakesideNpc.update(
      this.simTime,
      this.flightState.originOffset.x,
      this.flightState.originOffset.z,
    );

    // Execute full WebGL2 rendering pipeline
    this.renderFrame(cfg, dt);

    const cpuMs = performance.now() - cpuStart;
    this.qualityManager.recordFrame(rawFrameMs, cpuMs, this.latestGpuMs, dt);

    // Throttle React diagnostics updates to ~5 Hz (never 60Hz setState)
    if (now - this.lastDiagEmit >= 200) {
      this.lastDiagEmit = now;
      this.callbacks.onDiagnostics?.(this.getDiagnostics());
    }

    this.scheduleNextFrame();
  }

  public getDiagnostics(): EngineDiagnostics {
    const qSnap = this.qualityManager.getSnapshot();
    const cfg = this.qualityManager.getEffectiveConfig();
    const sSnap = this.streamer.getStats(cfg.maxCachedChunks, cfg.maxMacroChunks);
    const rlSnap = this.riverLife.getStats();

    return {
      fps: qSnap.fps,
      avgFrameMs: qSnap.avgFrameMs,
      p95FrameMs: qSnap.p95FrameMs,
      cpuMs: qSnap.cpuMs,
      gpuMs: qSnap.gpuMs,
      renderWidth: this.currentRenderWidth,
      renderHeight: this.currentRenderHeight,
      renderScale: qSnap.renderScale,
      activeTier: qSnap.activeTier,
      qualityPreset: this.qualityManager.mode,
      targetFps: this.qualityManager.targetFps,
      maxLod: this.streamer.isMaxLod(),
      toneMode: this.toneMode,
      godRayIntensity: this.godRayIntensity,
      dofEnabled: this.dofEnabled,
      dofIntensity: this.dofIntensity,
      vegetationEnabled: this.streamer.isVegetationEnabled(),
      detailLodCounts: sSnap.detailLodCounts,
      hdrEnabled: this.hdrEnabled,
      isSoftwareGl: this.isSoftwareGl,
      gpuRenderer: this.gpuRenderer,
      drawCalls: this.renderer.info.render.calls,
      triangles: this.renderer.info.render.triangles,
      visibleInstances: sSnap.visibleInstances,
      activeChunks: sSnap.activeChunks,
      maxCachedChunks: sSnap.maxCachedChunks,
      queueLength: sSnap.queueLength,
      worldX: this.flightState.worldPos.x,
      worldY: this.flightState.worldPos.y,
      worldZ: this.flightState.worldPos.z,
      speed: this.flightState.currentSpeed,
      flightMode: this.flightState.mode,
      originShifts: this.flightState.originShiftCount,
      pointerLocked: this.pointerLocked,
      slowingForStreaming: this.flightState.slowingForStreaming,
      seed: this.seedStr,
      floraDensity: rlSnap.floraDensity,
      fishDensity: rlSnap.fishDensity,
      activeFloraInstances: rlSnap.activeFloraInstances,
      activeFishCount: rlSnap.activeFishCount,
      waterMode: this.useDirectWater ? 'direct' : 'refracted',
    };
  }

  // --- Public Control API for React HUD ---

  public setMode(mode: FlightMode): void {
    setFlightMode(this.flightState, mode);
    if (mode === 'auto' && document.pointerLockElement === this.renderer?.domElement) {
      document.exitPointerLock?.();
    }
    this.callbacks.onModeChange?.(mode);
  }

  public setCruiseSpeed(speed: number): void {
    const clamped = Math.min(120, Math.max(15, speed));
    this.flightState.cruiseSpeed = clamped;
    this.callbacks.onSpeedChange?.(clamped);
  }

  public setQualityPreset(preset: QualityPreset): void {
    this.qualityManager.setMode(preset);
    this.allocateRenderTargets(this.qualityManager.getEffectiveConfig());
  }

  public setTargetFps(fps: 30 | 60): void {
    this.qualityManager.setTargetFps(fps);
  }

  public setMaxLod(enabled: boolean): void {
    this.streamer.setMaxLod(enabled);
    this.callbacks.onDiagnostics?.(this.getDiagnostics());
  }

  public isMaxLod(): boolean {
    return this.streamer.isMaxLod();
  }

  public setVegetationEnabled(enabled: boolean): void {
    const next = Boolean(enabled);
    this.streamer.setVegetationEnabled(next);
    this.riverLife.setFloraVisible(next);
    this.callbacks.onDiagnostics?.(this.getDiagnostics());
  }

  public isVegetationEnabled(): boolean {
    return this.streamer.isVegetationEnabled();
  }

  public setFloraDensity(densityPerChunk: number): void {
    this.riverLife.setFloraDensity(densityPerChunk);
    this.callbacks.onDiagnostics?.(this.getDiagnostics());
  }

  public setFishDensity(densityPerChunk: number): void {
    this.riverLife.setFishDensity(densityPerChunk);
    this.callbacks.onDiagnostics?.(this.getDiagnostics());
  }

  public setToneMode(mode: ToneMode): void {
    this.toneMode = mode;
    if (this.compositeMaterial) {
      this.compositeMaterial.uniforms.uToneMode.value = toneModeToUniform(mode);
    }
    this.callbacks.onDiagnostics?.(this.getDiagnostics());
  }

  public getToneMode(): ToneMode {
    return this.toneMode;
  }

  public setGodRayIntensity(intensity: number): void {
    this.godRayIntensity = clampGodRayIntensity(intensity);
    if (this.compositeMaterial) {
      this.compositeMaterial.uniforms.uGodRayIntensity.value = this.godRayIntensity;
    }
    this.callbacks.onDiagnostics?.(this.getDiagnostics());
  }

  public getGodRayIntensity(): number {
    return this.godRayIntensity;
  }

  public setDofEnabled(enabled: boolean): void {
    const next = Boolean(enabled);
    if (next && !this.dofEnabled) {
      this.resetAutoFocus = true;
    }
    this.dofEnabled = next;
    if (this.compositeMaterial) {
      this.compositeMaterial.uniforms.uDofEnabled.value = this.dofEnabled ? 1.0 : 0.0;
    }
    this.callbacks.onDiagnostics?.(this.getDiagnostics());
  }

  public getDofEnabled(): boolean {
    return this.dofEnabled;
  }

  public setDofIntensity(intensity: number): void {
    this.dofIntensity = clampDofIntensity(intensity);
    if (this.dofMaterial) {
      this.dofMaterial.uniforms.uDofIntensity.value = this.dofIntensity;
    }
    if (this.compositeMaterial) {
      this.compositeMaterial.uniforms.uDofIntensity.value = this.dofIntensity;
    }
    this.callbacks.onDiagnostics?.(this.getDiagnostics());
  }

  public getDofIntensity(): number {
    return this.dofIntensity;
  }

  public setSeed(seedStr: string): void {
    const clean = seedStr.trim() || DEFAULT_SEED;
    this.seedStr = clean;
    this.seedNum = hashSeed(clean);
    const prevMode = this.flightState.mode;
    const prevCruise = this.flightState.cruiseSpeed;
    this.flightState = createInitialFlightState(this.seedNum);
    this.flightState.cruiseSpeed = prevCruise;
    this.flightState.mode = prevMode;
    this.resetAutoFocus = true;
    this.streamer.setSeed(
      this.seedNum,
      this.flightState.originOffset.x,
      this.flightState.originOffset.z,
    );
    this.riverLife.setSeed(this.seedNum);
    this.lakesideNpc.setSeed(this.seedNum);
    this.callbacks.onDiagnostics?.(this.getDiagnostics());
  }

  /**
   * Moves the camera to a scenic 3/4 lakeside vantage point admiring the Lakeside Maiden NPC,
   * switching into Manual mode so the user can freely explore around the shore.
   */
  public visitLakesideNpc(): void {
    const p = this.lakesideNpc.getPlacement();
    setFlightMode(this.flightState, 'manual');
    this.flightState.worldPos.x = p.viewCamX;
    this.flightState.worldPos.y = p.viewCamY;
    this.flightState.worldPos.z = p.viewCamZ;
    this.flightState.velocity.x = 0;
    this.flightState.velocity.y = 0;
    this.flightState.velocity.z = 0;
    this.flightState.currentSpeed = 0;
    this.flightState.yaw = p.viewCamYaw;
    this.flightState.pitch = p.viewCamPitch;
    this.flightState.roll = 0;

    // Rebase floating origin cleanly near the lakeside so camera & NPC have maximum float precision
    const newOx = Math.round(p.viewCamX / CHUNK_SIZE) * CHUNK_SIZE;
    const newOz = Math.round(p.viewCamZ / CHUNK_SIZE) * CHUNK_SIZE;
    if (newOx !== this.flightState.originOffset.x || newOz !== this.flightState.originOffset.z) {
      this.flightState.originOffset.x = newOx;
      this.flightState.originOffset.z = newOz;
      this.flightState.originShiftCount++;
      this.streamer.rebaseOrigin(newOx, newOz);
    }

    this.resetAutoFocus = true;
    this.lakesideNpc.update(
      this.simTime,
      this.flightState.originOffset.x,
      this.flightState.originOffset.z,
    );
    this.callbacks.onModeChange?.('manual');
    this.callbacks.onDiagnostics?.(this.getDiagnostics());
  }

  public start(): void {
    if (this.running) return;
    this.running = true;
    this.lastTimestamp = performance.now();
    this.tick(this.lastTimestamp);
  }

  public stop(): void {
    this.running = false;
    if (this.isTimeoutHandle) {
      clearTimeout(this.frameHandle);
    } else {
      cancelAnimationFrame(this.frameHandle);
    }
  }

  private clearInputs(): void {
    this.manualInput.forward = false;
    this.manualInput.backward = false;
    this.manualInput.left = false;
    this.manualInput.right = false;
    this.manualInput.up = false;
    this.manualInput.down = false;
    this.manualInput.boost = false;
    this.isDraggingLook = false;
  }

  private attachEvents(): void {
    const canvas = this.renderer.domElement;

    const onResize = () => {
      const w = Math.max(1, this.container.clientWidth);
      const h = Math.max(1, this.container.clientHeight);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      const dpr = this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2);
      this.renderer.setPixelRatio(dpr);
      this.renderer.setSize(w, h, false);
      this.allocateRenderTargets(this.qualityManager.getEffectiveConfig());
    };

    const onVisibility = () => {
      this.pausedByVisibility = document.hidden;
      if (document.hidden) {
        this.clearInputs();
        if (this.isTimeoutHandle) clearTimeout(this.frameHandle);
        else cancelAnimationFrame(this.frameHandle);
      } else if (this.running && !this.contextLost) {
        this.lastTimestamp = performance.now();
        this.scheduleNextFrame();
      }
    };

    const onBlur = () => this.clearInputs();

    const onKeyDown = (e: KeyboardEvent) => {
      // Ignore keys when typing in seed input
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      switch (e.code) {
        case 'KeyW':
        case 'ArrowUp':
          this.manualInput.forward = true;
          break;
        case 'KeyS':
        case 'ArrowDown':
          this.manualInput.backward = true;
          break;
        case 'KeyA':
        case 'ArrowLeft':
          this.manualInput.left = true;
          break;
        case 'KeyD':
        case 'ArrowRight':
          this.manualInput.right = true;
          break;
        case 'KeyE':
        case 'Space':
          this.manualInput.up = true;
          break;
        case 'KeyQ':
        case 'ControlLeft':
          this.manualInput.down = true;
          break;
        case 'ShiftLeft':
        case 'ShiftRight':
          this.manualInput.boost = true;
          break;
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      switch (e.code) {
        case 'KeyW':
        case 'ArrowUp':
          this.manualInput.forward = false;
          break;
        case 'KeyS':
        case 'ArrowDown':
          this.manualInput.backward = false;
          break;
        case 'KeyA':
        case 'ArrowLeft':
          this.manualInput.left = false;
          break;
        case 'KeyD':
        case 'ArrowRight':
          this.manualInput.right = false;
          break;
        case 'KeyE':
        case 'Space':
          this.manualInput.up = false;
          break;
        case 'KeyQ':
        case 'ControlLeft':
          this.manualInput.down = false;
          break;
        case 'ShiftLeft':
        case 'ShiftRight':
          this.manualInput.boost = false;
          break;
      }
    };

    const onPointerDown = (e: PointerEvent) => {
      if (this.flightState.mode !== 'manual') return;
      if (e.button !== 0) return;

      // Start drag-to-look immediately (reliable fallback when Pointer Lock is blocked or user drags)
      this.isDraggingLook = true;
      this.pointerDownX = e.clientX;
      this.pointerDownY = e.clientY;
      this.pointerDraggedDist = 0;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
    };

    const onPointerMove = (e: PointerEvent) => {
      if (this.flightState.mode !== 'manual') return;
      const sensitivity = 0.0024;
      if (this.pointerLocked) {
        this.manualInput.lookDeltaX += e.movementX * sensitivity;
        this.manualInput.lookDeltaY += e.movementY * sensitivity;
      } else if (this.isDraggingLook) {
        const dx = e.clientX - this.lastPointerX;
        const dy = e.clientY - this.lastPointerY;
        this.lastPointerX = e.clientX;
        this.lastPointerY = e.clientY;
        this.pointerDraggedDist = Math.hypot(
          e.clientX - this.pointerDownX,
          e.clientY - this.pointerDownY,
        );
        this.manualInput.lookDeltaX += dx * sensitivity * 1.45;
        this.manualInput.lookDeltaY += dy * sensitivity * 1.45;
      }
    };

    const onPointerUp = (e: PointerEvent) => {
      const wasDragging = this.isDraggingLook;
      this.isDraggingLook = false;

      // Clean click on canvas (without dragging) requests Pointer Lock if available
      if (
        wasDragging &&
        e.target === canvas &&
        this.flightState.mode === 'manual' &&
        !this.pointerLocked &&
        this.pointerDraggedDist < 5 &&
        typeof canvas.requestPointerLock === 'function'
      ) {
        try {
          const maybePromise = canvas.requestPointerLock() as unknown as Promise<void> | undefined;
          if (maybePromise && typeof maybePromise.catch === 'function') {
            maybePromise.catch(() => {});
          }
        } catch {
          // Drag-to-look remains active when pointer lock is unavailable
        }
      }
    };

    const onPointerLockChange = () => {
      this.pointerLocked = document.pointerLockElement === canvas;
      this.callbacks.onPointerLockChange?.(this.pointerLocked);
    };

    const onWheel = (e: WheelEvent) => {
      if (this.flightState.mode !== 'manual') return;
      const delta = -Math.sign(e.deltaY) * 4;
      this.setCruiseSpeed(this.flightState.cruiseSpeed + delta);
    };

    const onContextLost = (e: Event) => {
      e.preventDefault();
      this.contextLost = true;
      this.clearInputs();
      if (this.isTimeoutHandle) clearTimeout(this.frameHandle);
      else cancelAnimationFrame(this.frameHandle);
      this.callbacks.onStatusChange?.('context-lost');
    };

    const onContextRestored = () => {
      this.contextLost = false;
      this.autofocusTargets?.[0].dispose();
      this.autofocusTargets?.[1].dispose();
      this.autofocusTargets = null;
      this.resetAutoFocus = true;
      this.allocateRenderTargets(this.qualityManager.getEffectiveConfig());
      this.callbacks.onStatusChange?.('ready');
      this.lastTimestamp = performance.now();
      this.scheduleNextFrame();
    };

    window.addEventListener('resize', onResize);
    window.addEventListener('blur', onBlur);
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    document.addEventListener('visibilitychange', onVisibility);
    document.addEventListener('pointerlockchange', onPointerLockChange);
    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('wheel', onWheel, { passive: true });
    canvas.addEventListener('webglcontextlost', onContextLost);
    canvas.addEventListener('webglcontextrestored', onContextRestored);

    this.boundHandlers.push(
      () => window.removeEventListener('resize', onResize),
      () => window.removeEventListener('blur', onBlur),
      () => window.removeEventListener('keydown', onKeyDown),
      () => window.removeEventListener('keyup', onKeyUp),
      () => window.removeEventListener('pointermove', onPointerMove),
      () => window.removeEventListener('pointerup', onPointerUp),
      () => document.removeEventListener('visibilitychange', onVisibility),
      () => document.removeEventListener('pointerlockchange', onPointerLockChange),
      () => canvas.removeEventListener('pointerdown', onPointerDown),
      () => canvas.removeEventListener('wheel', onWheel),
      () => canvas.removeEventListener('webglcontextlost', onContextLost),
      () => canvas.removeEventListener('webglcontextrestored', onContextRestored),
    );
  }

  private exposeDebugBridge(): void {
    // Non-visual inspection bridge for automated browser verification
    (window as unknown as Record<string, unknown>).__RIVERWILD__ = {
      getDiagnostics: () => this.getDiagnostics(),
      advanceSimulation: (seconds: number) => {
        const steps = Math.max(1, Math.round(seconds / 0.05));
        for (let i = 0; i < steps; i++) {
          const rebase = stepFlightController(this.flightState, this.manualInput, this.seedNum, 0.05);
          if (rebase.rebased) {
            this.streamer.rebaseOrigin(
              this.flightState.originOffset.x,
              this.flightState.originOffset.z,
            );
          }
        }
        return this.getDiagnostics();
      },
      setCameraWorldPos: (x: number, y: number, z: number, yaw?: number, pitch?: number) => {
        this.flightState.worldPos.x = x;
        this.flightState.worldPos.y = y;
        this.flightState.worldPos.z = z;
        this.flightState.velocity.x = 0;
        this.flightState.velocity.y = 0;
        this.flightState.velocity.z = 0;
        this.flightState.currentSpeed = 0;
        this.flightState.roll = 0;
        if (yaw !== undefined) this.flightState.yaw = yaw;
        if (pitch !== undefined) this.flightState.pitch = pitch;
        this.resetAutoFocus = true;
      },
      getRiverCenterAtZ: (z: number) => sampleRiverAtZ(z, this.seedNum),
      getSideLakeBasin: (index = 0) => getSideLakeBasin(this.seedNum, index),
      getLakesideNpcPlacement: () => this.lakesideNpc.getPlacement(),
      visitLakesideNpc: () => this.visitLakesideNpc(),
      setMode: (mode: FlightMode) => this.setMode(mode),
      setMaxLod: (enabled: boolean) => this.setMaxLod(enabled),
      setToneMode: (mode: ToneMode) => this.setToneMode(mode),
      setGodRayIntensity: (intensity: number) => this.setGodRayIntensity(intensity),
      setDofEnabled: (enabled: boolean) => this.setDofEnabled(enabled),
      setDofIntensity: (intensity: number) => this.setDofIntensity(intensity),
      setVegetationEnabled: (enabled: boolean) => this.setVegetationEnabled(enabled),
      setFloraDensity: (d: number) => this.setFloraDensity(d),
      setFishDensity: (d: number) => this.setFishDensity(d),
      getGlError: () => this.gl.getError(),
    };
  }

  public dispose(): void {
    this.stop();
    for (const unbind of this.boundHandlers) unbind();
    this.boundHandlers.length = 0;

    if (this.gl && this.pendingQueries.length > 0) {
      for (const q of this.pendingQueries) this.gl.deleteQuery(q);
      this.pendingQueries.length = 0;
    }

    this.streamer?.dispose();
    this.riverLife?.dispose();
    this.lakesideNpc?.dispose();
    this.terrainTextures?.dispose();
    this.vegGeos?.dispose();
    this.boulderGeos?.dispose();
    this.shadowTarget?.dispose();
    this.mountainShadowTarget?.dispose();
    this.opaqueTarget?.dispose();
    this.finalTarget?.dispose();
    this.volTarget?.dispose();
    this.dofTarget?.dispose();
    this.autofocusTargets?.[0].dispose();
    this.autofocusTargets?.[1].dispose();
    this.autofocusTargets = null;

    this.skyMaterial?.dispose();
    this.terrainMaterial?.dispose();
    this.macroTerrainMaterial?.dispose();
    this.terrainShadowMaterial?.dispose();
    this.boulderMaterial?.dispose();
    this.boulderShadowMaterial?.dispose();
    this.foliageMaterial?.dispose();
    this.foliageShadowMaterial?.dispose();
    this.opaqueCopyMaterial?.dispose();
    this.riverMaterial?.dispose();
    this.macroRiverMaterial?.dispose();
    this.volumetricMaterial?.dispose();
    this.autofocusMaterial?.dispose();
    this.dofMaterial?.dispose();
    this.compositeMaterial?.dispose();
    this.postQuadGeo?.dispose();

    if (this.renderer) {
      const canvas = this.renderer.domElement;
      this.renderer.dispose();
      canvas.remove();
    }
  }
}
