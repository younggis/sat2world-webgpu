import * as ort from 'onnxruntime-web/webgpu';
import * as turf from '@turf/turf';
import { contours } from 'd3-contour';
import type { Feature, Polygon, Position } from 'geojson';
import {
  tileKey,
  tilePixelToLngLat,
  tileToBounds,
  type TileCoord,
} from '../utils/tiles';
import {
  regularizeBuildingPolygon,
  smoothPolygon,
  type GeoBounds,
} from '../utils/geometry';

export type InferenceBackend = 'WebGPU' | 'WASM';

export interface BuildingProperties {
  height: number;
  area: number;
  color: string;
  tileKey: string;
  touchesEdge: boolean;
}

export interface AreaFeatureProperties {
  area: number;
  tileKey: string;
  touchesEdge?: boolean;
}

export type BuildingFeature = Feature<Polygon, BuildingProperties>;
export type RoadFeature = Feature<Polygon, AreaFeatureProperties>;
export type RailwayFeature = Feature<Polygon, AreaFeatureProperties>;
export type WaterFeature = Feature<Polygon, AreaFeatureProperties>;
export type GrassFeature = Feature<Polygon, AreaFeatureProperties>;
export type AgricultureFeature = Feature<Polygon, AreaFeatureProperties>;
export type PlazaFeature = Feature<Polygon, AreaFeatureProperties>;
export type TreePoint = [number, number];

export interface ModelSpec {
  id: string;
  modelUrl: string;
  labelsUrl: string;
}

export type WorkerRequest =
  | { type: 'init'; spec: ModelSpec }
  | { type: 'switchModel'; spec: ModelSpec }
  | {
      type: 'infer';
      tile: TileCoord;
      nextTile?: TileCoord;
      modelId: string;
      need2dMask: boolean;
    };

export type WorkerResponse =
  | { type: 'ready'; backend: InferenceBackend; modelId: string }
  | {
      type: 'result';
      modelId: string;
      tile: TileCoord;
      pngBlob: Blob | null;
      buildings: BuildingFeature[];
      majorRoads: RoadFeature[];
      minorRoads: RoadFeature[];
      railways: RailwayFeature[];
      water: WaterFeature[];
      grass: GrassFeature[];
      agriculture: AgricultureFeature[];
      plazas: PlazaFeature[];
      treePoints: TreePoint[];
      inferenceMs: number;
      backend: InferenceBackend;
    }
  | { type: 'error'; tile?: TileCoord; modelId?: string; message: string };

interface ActiveClassSchema {
  numSemClasses: number;
  buildingId: number;
  roadMajorId: number;
  roadMinorId: number;
  railwayId: number;
  waterId: number;
  forestId: number;
  grassId: number;
  farmlandId: number;
  plazaId: number;
  boundaryChannel: number;
  heightChannel: number;
  classRgba: Record<number, [number, number, number, number]>;
}

const INPUT_SIZE = 512;
const WORK_MASK_SIZE = 128; // 极速 128x128 轮廓提取（CPU 后处理 < 12ms），边界切分与高度仍读 512x512 原生精度
const IMAGENET_MEAN = [0.485, 0.456, 0.406] as const;
const IMAGENET_STD = [0.229, 0.224, 0.225] as const;

const BOUNDARY_CUT_THRESHOLD_WEIGHTED = 0.52;
const BOUNDARY_CUT_THRESHOLD_UNWEIGHTED = 0.28;
const MIN_BUILDING_HEIGHT_M = 4.5;
const MAX_BUILDING_HEIGHT_M = 58;
const MIN_BUILDING_AREA_M2 = 22;
const MIN_ROAD_AREA_M2 = 18;
const MIN_RAILWAY_AREA_M2 = 20;
const MIN_WATER_AREA_M2 = 35;
const MIN_GRASS_AREA_M2 = 30;
const MIN_AGRI_AREA_M2 = 50;
const MIN_PLAZA_AREA_M2 = 45;
const MAX_TREES_PER_TILE = 320;

ort.env.wasm.wasmPaths = new URL('/ort/', self.location.origin).href;
ort.env.wasm.numThreads = 1;

let session: ort.InferenceSession | null = null;
let activeBackend: InferenceBackend = 'WASM';
let activeModelId = '';
let schema: ActiveClassSchema = {
  numSemClasses: 9,
  buildingId: 1,
  roadMajorId: 2,
  roadMinorId: -1,
  railwayId: 3,
  waterId: 4,
  forestId: 5,
  grassId: 6,
  farmlandId: 7,
  plazaId: 8,
  boundaryChannel: 9,
  heightChannel: 10,
  classRgba: {},
};

const inputCanvas = new OffscreenCanvas(INPUT_SIZE, INPUT_SIZE);
const inputCtx = inputCanvas.getContext('2d', { willReadFrequently: true });
const maskCanvas = new OffscreenCanvas(WORK_MASK_SIZE, WORK_MASK_SIZE);
const maskCtx = maskCanvas.getContext('2d');

// 复用单个输入 Float32Array 避免频繁 GC
const sharedTensorData = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);

// 单槽预取缓存：在 WebGPU 推理当前瓦片的同时后台预取下一张瓦片，消除网络空等
let prefetchedKey: string | null = null;
let prefetchedPromise: Promise<ImageBitmap> | null = null;

async function hasWebGPUAdapter(): Promise<boolean> {
  try {
    const nav = self.navigator as Navigator & {
      gpu?: { requestAdapter: () => Promise<unknown | null> };
    };
    if (!nav.gpu) return false;
    const adapter = await nav.gpu.requestAdapter();
    return adapter !== null;
  } catch {
    return false;
  }
}

async function parseLabelsSchema(labelsUrl: string): Promise<ActiveClassSchema> {
  const res = await fetch(labelsUrl);
  if (!res.ok) {
    throw new Error(`Failed to fetch labels (${res.status}): ${labelsUrl}`);
  }
  const meta = (await res.json()) as {
    id2label?: Record<string, string>;
    boundary_channel?: number;
    height_channel?: number;
  };

  const id2label = meta.id2label ?? {};
  const entries = Object.entries(id2label)
    .map(([k, v]) => [Number(k), String(v).toLowerCase()] as const)
    .sort((a, b) => a[0] - b[0]);

  const s: ActiveClassSchema = {
    numSemClasses: entries.length || 9,
    buildingId: -1,
    roadMajorId: -1,
    roadMinorId: -1,
    railwayId: -1,
    waterId: -1,
    forestId: -1,
    grassId: -1,
    farmlandId: -1,
    plazaId: -1,
    boundaryChannel:
      typeof meta.boundary_channel === 'number' ? meta.boundary_channel : -1,
    heightChannel:
      typeof meta.height_channel === 'number' ? meta.height_channel : -1,
    classRgba: {},
  };

  for (const [id, name] of entries) {
    if (name.includes('building') || name.includes('residential')) {
      s.buildingId = id;
      s.classRgba[id] = [239, 68, 68, 165];
    } else if (name === 'road_major' || name === 'road') {
      s.roadMajorId = id;
      s.classRgba[id] = [241, 196, 15, 165];
    } else if (name === 'road_minor') {
      s.roadMinorId = id;
      s.classRgba[id] = [148, 163, 184, 145];
    } else if (name.includes('rail')) {
      s.railwayId = id;
      s.classRgba[id] = [245, 158, 11, 165];
    } else if (name.includes('water') || name.includes('river')) {
      s.waterId = id;
      s.classRgba[id] = [59, 130, 246, 175];
    } else if (name.includes('forest') || name.includes('tree')) {
      s.forestId = id;
      s.classRgba[id] = [22, 163, 74, 155];
    } else if (name.includes('grass') || name.includes('range')) {
      s.grassId = id;
      s.classRgba[id] = [132, 204, 22, 135];
    } else if (name.includes('agricult') || name.includes('farm')) {
      s.farmlandId = id;
      s.classRgba[id] = [190, 242, 100, 120];
    } else if (
      name.includes('plaza') ||
      name.includes('sports') ||
      name.includes('barren')
    ) {
      s.plazaId = id;
      s.classRgba[id] = [189, 147, 108, 125];
    }
  }

  return s;
}

async function loadModel(spec: ModelSpec): Promise<void> {
  if (session) {
    try {
      await session.release();
    } catch {
      // Ignore release errors
    }
    session = null;
  }

  schema = await parseLabelsSchema(spec.labelsUrl);

  const canTryWebGPU = await hasWebGPUAdapter();
  if (canTryWebGPU) {
    try {
      session = await ort.InferenceSession.create(spec.modelUrl, {
        executionProviders: ['webgpu'],
        graphOptimizationLevel: 'all',
      });
      activeBackend = 'WebGPU';
      activeModelId = spec.id;
      self.postMessage({
        type: 'ready',
        backend: activeBackend,
        modelId: activeModelId,
      } satisfies WorkerResponse);
      return;
    } catch (err) {
      console.warn('[aiWorker] WebGPU init failed, falling back to WASM:', err);
    }
  }

  session = await ort.InferenceSession.create(spec.modelUrl, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  activeBackend = 'WASM';
  activeModelId = spec.id;
  self.postMessage({
    type: 'ready',
    backend: activeBackend,
    modelId: activeModelId,
  } satisfies WorkerResponse);
}

/**
 * 直接拉取单张 Z17 Esri 瓦片（优先命中 MapLibre 底图刚加载的浏览器 HTTP 缓存，耗时 ~2-5ms）
 */
async function fetchTileBitmap(tile: TileCoord): Promise<ImageBitmap> {
  const url = `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/${tile.z}/${tile.y}/${tile.x}`;
  const res = await fetch(url, { mode: 'cors', cache: 'force-cache' });
  if (!res.ok) {
    throw new Error(`Tile fetch failed (${res.status}): ${url}`);
  }
  const blob = await res.blob();
  return createImageBitmap(blob);
}

function startPrefetch(tile?: TileCoord): void {
  if (!tile) return;
  const key = tileKey(tile);
  if (prefetchedKey === key && prefetchedPromise) return;
  prefetchedKey = key;
  prefetchedPromise = fetchTileBitmap(tile).catch(() => {
    if (prefetchedKey === key) {
      prefetchedKey = null;
      prefetchedPromise = null;
    }
    throw new Error('prefetch failed');
  });
}

async function acquireTileBitmap(tile: TileCoord): Promise<ImageBitmap> {
  const key = tileKey(tile);
  if (prefetchedKey === key && prefetchedPromise) {
    const p = prefetchedPromise;
    prefetchedKey = null;
    prefetchedPromise = null;
    try {
      return await p;
    } catch {
      // Fallback to fresh fetch
    }
  }
  return fetchTileBitmap(tile);
}

function prepareTensorFromBitmap(bitmap: ImageBitmap): Uint8ClampedArray {
  if (!inputCtx) {
    throw new Error('Failed to acquire 2D context on OffscreenCanvas');
  }
  inputCtx.drawImage(bitmap, 0, 0, INPUT_SIZE, INPUT_SIZE);
  const { data } = inputCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);

  const area = INPUT_SIZE * INPUT_SIZE;
  const invStd0 = 1 / (255 * IMAGENET_STD[0]);
  const invStd1 = 1 / (255 * IMAGENET_STD[1]);
  const invStd2 = 1 / (255 * IMAGENET_STD[2]);
  const offset0 = IMAGENET_MEAN[0] / IMAGENET_STD[0];
  const offset1 = IMAGENET_MEAN[1] / IMAGENET_STD[1];
  const offset2 = IMAGENET_MEAN[2] / IMAGENET_STD[2];

  for (let i = 0; i < area; i++) {
    const rgbaIdx = i * 4;
    sharedTensorData[i] = data[rgbaIdx] * invStd0 - offset0;
    sharedTensorData[area + i] = data[rgbaIdx + 1] * invStd1 - offset1;
    sharedTensorData[2 * area + i] = data[rgbaIdx + 2] * invStd2 - offset2;
  }

  return data;
}

function decodeLogitsFast(
  logitsData: Float32Array,
  numChannels: number,
  outH: number,
  outW: number
): {
  classMap: Uint8Array;
  buildingMask: Uint8Array | null;
  heightMapM: Float32Array | null;
} {
  const semClasses = Math.min(schema.numSemClasses, numChannels);
  const hasBoundary =
    schema.boundaryChannel >= 0 && numChannels > schema.boundaryChannel;
  const hasHeight =
    schema.heightChannel >= 0 && numChannels > schema.heightChannel;
  const fullArea = outH * outW;

  const workW = WORK_MASK_SIZE;
  const workH = WORK_MASK_SIZE;
  const workArea = workW * workH;
  const classMap = new Uint8Array(workArea);
  const buildingMask = new Uint8Array(workArea);
  const heightMapM = hasHeight ? new Float32Array(workArea) : null;

  const strideY = Math.max(1, Math.floor(outH / workH));
  const strideX = Math.max(1, Math.floor(outW / workW));
  const bndBase = hasBoundary ? schema.boundaryChannel * fullArea : 0;
  const hgtBase = hasHeight ? schema.heightChannel * fullArea : 0;
  const bndThreshold =
    schema.heightChannel >= 0
      ? BOUNDARY_CUT_THRESHOLD_WEIGHTED
      : BOUNDARY_CUT_THRESHOLD_UNWEIGHTED;
  let hasAnyBuilding = false;

  for (let wy = 0; wy < workH; wy++) {
    const fy = Math.min(outH - 1, wy * strideY + (strideY >> 1));
    const workRow = wy * workW;

    for (let wx = 0; wx < workW; wx++) {
      const fx = Math.min(outW - 1, wx * strideX + (strideX >> 1));
      const p = fy * outW + fx;

      let bestClass = 0;
      let bestScore = logitsData[p];
      for (let c = 1; c < semClasses; c++) {
        const score = logitsData[c * fullArea + p];
        if (score > bestScore) {
          bestScore = score;
          bestClass = c;
        }
      }

      const wp = workRow + wx;
      classMap[wp] = bestClass;

      if (heightMapM) {
        const rawH = logitsData[hgtBase + p];
        const log1pH = rawH > 20 ? rawH : Math.log1p(Math.exp(rawH));
        heightMapM[wp] = Math.min(
          MAX_BUILDING_HEIGHT_M,
          Math.max(MIN_BUILDING_HEIGHT_M, Math.expm1(log1pH))
        );
      }

      if (bestClass === schema.buildingId) {
        let isBoundary = false;
        if (hasBoundary) {
          // 采样 512x512 对应单元格中心的边界概率，保持快速且精准切分楼栋
          const bProb = 1 / (1 + Math.exp(-logitsData[bndBase + p]));
          if (bProb >= bndThreshold) {
            isBoundary = true;
          }
        }
        if (!isBoundary) {
          buildingMask[wp] = 1;
          hasAnyBuilding = true;
        }
      }
    }
  }

  return {
    classMap,
    buildingMask: hasAnyBuilding ? buildingMask : null,
    heightMapM,
  };
}

async function renderMaskPng(
  classMap: Uint8Array,
  height: number,
  width: number
): Promise<Blob> {
  if (!maskCtx) {
    throw new Error('Failed to acquire 2D context on mask OffscreenCanvas');
  }

  const area = height * width;
  const imageData = maskCtx.createImageData(width, height);
  const out = imageData.data;

  for (let p = 0; p < area; p++) {
    const rgba = schema.classRgba[classMap[p]];
    if (rgba) {
      const idx = p * 4;
      out[idx] = rgba[0];
      out[idx + 1] = rgba[1];
      out[idx + 2] = rgba[2];
      out[idx + 3] = rgba[3];
    }
  }

  maskCtx.putImageData(imageData, 0, 0);
  return maskCanvas.convertToBlob({ type: 'image/png' });
}

function buildBinaryMask(
  classMap: Uint8Array,
  targetClassId: number
): Uint8Array | null {
  if (targetClassId < 0) return null;
  const mask = new Uint8Array(classMap.length);
  let hasAny = false;
  for (let i = 0; i < classMap.length; i++) {
    if (classMap[i] === targetClassId) {
      mask[i] = 1;
      hasAny = true;
    }
  }
  return hasAny ? mask : null;
}

function dilateDisk(
  src: Uint8Array,
  width: number,
  height: number,
  radius: number
): Uint8Array {
  if (radius <= 0) return src;
  const offsets: Array<[number, number]> = [];
  const r2 = radius * radius + 0.25;
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      if (dx * dx + dy * dy <= r2) offsets.push([dx, dy]);
    }
  }

  const dst = new Uint8Array(src.length);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (!src[y * width + x]) continue;
      for (const [dx, dy] of offsets) {
        const nx = x + dx;
        const ny = y + dy;
        if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
          dst[ny * width + nx] = 1;
        }
      }
    }
  }
  return dst;
}

function erodeDisk(
  src: Uint8Array,
  width: number,
  height: number,
  radius: number
): Uint8Array {
  if (radius <= 0) return src;
  const offsets: Array<[number, number]> = [];
  const r2 = radius * radius + 0.25;
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      if (dx * dx + dy * dy <= r2) offsets.push([dx, dy]);
    }
  }

  const dst = new Uint8Array(src.length);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      if (!src[row + x]) continue;
      let all = 1;
      for (const [dx, dy] of offsets) {
        const nx = x + dx;
        const ny = y + dy;
        if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
        if (!src[ny * width + nx]) {
          all = 0;
          break;
        }
      }
      if (all) dst[row + x] = 1;
    }
  }
  return dst;
}

function closeBinaryMask(
  src: Uint8Array,
  width: number,
  height: number,
  dilateRadius: number,
  erodeRadius: number
): Uint8Array {
  return erodeDisk(
    dilateDisk(src, width, height, dilateRadius),
    width,
    height,
    erodeRadius
  );
}

function directionalCloseRoadMask(
  src: Uint8Array,
  width: number,
  height: number,
  halfLen = 4
): Uint8Array {
  const dirs: Array<[number, number]> = [
    [1, 0],
    [0, 1],
    [1, 1],
    [1, -1],
  ];
  const result = new Uint8Array(src);

  for (const [dx, dy] of dirs) {
    const dilated = new Uint8Array(src.length);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (!src[y * width + x]) continue;
        for (let k = -halfLen; k <= halfLen; k++) {
          const nx = x + dx * k;
          const ny = y + dy * k;
          if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
            dilated[ny * width + nx] = 1;
          }
        }
      }
    }

    const erodeLen = Math.max(1, halfLen - 1);
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        if (!dilated[row + x]) continue;
        let all = 1;
        for (let k = -erodeLen; k <= erodeLen; k++) {
          const nx = x + dx * k;
          const ny = y + dy * k;
          if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
          if (!dilated[ny * width + nx]) {
            all = 0;
            break;
          }
        }
        if (all) result[row + x] = 1;
      }
    }
  }

  return closeBinaryMask(result, width, height, 1, 1);
}

function pointInRing(px: number, py: number, ring: Position[]): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0];
    const yi = ring[i][1];
    const xj = ring[j][0];
    const yj = ring[j][1];
    const intersect =
      yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function clampByte(v: number, min = 0, max = 255): number {
  return Math.min(max, Math.max(min, Math.round(v)));
}

function rgbToHex(r: number, g: number, b: number): string {
  return `#${clampByte(r).toString(16).padStart(2, '0')}${clampByte(g)
    .toString(16)
    .padStart(2, '0')}${clampByte(b).toString(16).padStart(2, '0')}`;
}

function sampleRoofColorAndHeight(
  outerPixelRing: Position[],
  buildingMask: Uint8Array,
  heightMapM: Float32Array | null,
  maskWidth: number,
  maskHeight: number,
  rgbaData: Uint8ClampedArray,
  areaM2: number
): { color: string; heightM: number } {
  let minX = maskWidth - 1;
  let minY = maskHeight - 1;
  let maxX = 0;
  let maxY = 0;

  for (const [x, y] of outerPixelRing) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }

  const x0 = Math.max(0, Math.floor(minX));
  const y0 = Math.max(0, Math.floor(minY));
  const x1 = Math.min(maskWidth - 1, Math.ceil(maxX));
  const y1 = Math.min(maskHeight - 1, Math.ceil(maxY));

  const scaleX = INPUT_SIZE / maskWidth;
  const scaleY = INPUT_SIZE / maskHeight;
  const step = Math.max(1, Math.floor(Math.max(x1 - x0, y1 - y0) / 10));

  const samples: Array<{ r: number; g: number; b: number; luma: number }> = [];
  const heights: number[] = [];

  for (let my = y0; my <= y1; my += step) {
    const row = my * maskWidth;
    for (let mx = x0; mx <= x1; mx += step) {
      if (!buildingMask[row + mx]) continue;
      if (!pointInRing(mx + 0.5, my + 0.5, outerPixelRing)) continue;

      const sx = Math.min(INPUT_SIZE - 1, Math.floor((mx + 0.5) * scaleX));
      const sy = Math.min(INPUT_SIZE - 1, Math.floor((my + 0.5) * scaleY));
      const idx = (sy * INPUT_SIZE + sx) * 4;
      const r = rgbaData[idx];
      const g = rgbaData[idx + 1];
      const b = rgbaData[idx + 2];
      samples.push({ r, g, b, luma: 0.299 * r + 0.587 * g + 0.114 * b });

      if (heightMapM) {
        const h = heightMapM[row + mx];
        if (Number.isFinite(h) && h > 2.5) heights.push(h);
      }
    }
  }

  let color = '#dfd9ce';
  if (samples.length > 0) {
    samples.sort((a, b) => a.luma - b.luma);
    const start = samples.length >= 6 ? Math.floor(samples.length * 0.2) : 0;
    const end =
      samples.length >= 6
        ? Math.max(start + 1, Math.ceil(samples.length * 0.85))
        : samples.length;

    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    const count = end - start;
    for (let i = start; i < end; i++) {
      sumR += samples[i].r;
      sumG += samples[i].g;
      sumB += samples[i].b;
    }

    let avgR = (sumR / count) * 1.1;
    let avgG = (sumG / count) * 1.1;
    let avgB = (sumB / count) * 1.1;
    const avgLuma = 0.299 * avgR + 0.587 * avgG + 0.114 * avgB;
    if (avgLuma > 1 && avgLuma < 82) {
      const lift = 82 / avgLuma;
      avgR *= lift;
      avgG *= lift;
      avgB *= lift;
    }
    color = rgbToHex(
      clampByte(avgR, 58, 240),
      clampByte(avgG, 58, 240),
      clampByte(avgB, 58, 240)
    );
  }

  let heightM: number;
  if (heights.length > 0) {
    heights.sort((a, b) => a - b);
    heightM = heights[Math.floor(heights.length * 0.6)];
  } else {
    heightM = areaM2 > 2000 ? 22 : areaM2 > 600 ? 15 : areaM2 > 200 ? 9.5 : 5.5;
  }

  heightM =
    Math.round(
      Math.min(MAX_BUILDING_HEIGHT_M, Math.max(MIN_BUILDING_HEIGHT_M, heightM)) *
        10
    ) / 10;

  return { color, heightM };
}

function ringTouchesTileEdge(
  pixelRing: Position[],
  width: number,
  height: number
): boolean {
  const margin = 2.6;
  for (const [px, py] of pixelRing) {
    if (
      px <= margin ||
      py <= margin ||
      px >= width - margin ||
      py >= height - margin
    ) {
      return true;
    }
  }
  return false;
}

function extractPolygonsFromMask(
  binaryMask: Uint8Array | null,
  width: number,
  height: number,
  tile: TileCoord,
  minAreaM2: number,
  simplifyTolerance: number
): Array<{
  feature: Feature<Polygon>;
  area: number;
  outerPixelRing: Position[];
  touchesEdge: boolean;
}> {
  if (!binaryMask) return [];

  const values = new Float32Array(binaryMask.length);
  let hasAny = false;
  for (let i = 0; i < binaryMask.length; i++) {
    if (binaryMask[i]) {
      values[i] = 1;
      hasAny = true;
    }
  }
  if (!hasAny) return [];

  const contourGenerator = contours().size([width, height]).thresholds([0.5]);
  const multiPolys = contourGenerator(values as unknown as number[]);
  if (multiPolys.length === 0) return [];

  const results: Array<{
    feature: Feature<Polygon>;
    area: number;
    outerPixelRing: Position[];
    touchesEdge: boolean;
  }> = [];

  for (const multiPoly of multiPolys) {
    for (const polyRings of multiPoly.coordinates) {
      const geoRings: Position[][] = [];

      for (const ring of polyRings) {
        if (ring.length < 4) continue;
        const projected: Position[] = ring.map(([px, py]) =>
          tilePixelToLngLat(tile, px, py, width, height)
        );
        const first = projected[0];
        const last = projected[projected.length - 1];
        if (first[0] !== last[0] || first[1] !== last[1]) {
          projected.push([first[0], first[1]]);
        }
        if (projected.length >= 4) geoRings.push(projected);
      }

      if (geoRings.length === 0) continue;

      try {
        const rawPoly = turf.polygon(geoRings);
        const simplified = turf.simplify(rawPoly, {
          tolerance: simplifyTolerance,
          highQuality: false,
          mutate: false,
        }) as Feature<Polygon>;

        const outerRing = simplified.geometry?.coordinates?.[0];
        if (!outerRing || outerRing.length < 4) continue;

        const polyArea = turf.area(simplified);
        if (polyArea < minAreaM2) continue;

        results.push({
          feature: simplified,
          area: polyArea,
          outerPixelRing: polyRings[0],
          touchesEdge: ringTouchesTileEdge(polyRings[0], width, height),
        });
      } catch {
        // Ignore degenerate micro-polygons
      }
    }
  }

  return results;
}

function sampleTreePoints(
  classMap: Uint8Array,
  rgbaData: Uint8ClampedArray,
  width: number,
  height: number,
  tile: TileCoord
): TreePoint[] {
  const candidates: TreePoint[] = [];
  const scaleX = INPUT_SIZE / width;
  const scaleY = INPUT_SIZE / height;

  for (let y = 1; y < height - 1; y += 3) {
    for (let x = 1; x < width - 1; x += 3) {
      const jx = Math.min(
        width - 1,
        Math.max(0, Math.round(x + (Math.random() - 0.5) * 2.2))
      );
      const jy = Math.min(
        height - 1,
        Math.max(0, Math.round(y + (Math.random() - 0.5) * 2.2))
      );

      const cls = classMap[jy * width + jx];
      let isTree = cls === schema.forestId;

      if (!isTree && (cls === 0 || cls === schema.grassId)) {
        const sx = Math.min(INPUT_SIZE - 1, Math.floor((jx + 0.5) * scaleX));
        const sy = Math.min(INPUT_SIZE - 1, Math.floor((jy + 0.5) * scaleY));
        const idx = (sy * INPUT_SIZE + sx) * 4;
        const r = rgbaData[idx];
        const g = rgbaData[idx + 1];
        const b = rgbaData[idx + 2];
        const luma = 0.299 * r + 0.587 * g + 0.114 * b;
        if (g > r + 9 && g > b + 7 && luma >= 20 && luma <= 108) {
          isTree = true;
        }
      }

      if (isTree) {
        candidates.push(
          tilePixelToLngLat(tile, jx + 0.5, jy + 0.5, width, height)
        );
      }
    }
  }

  if (candidates.length <= MAX_TREES_PER_TILE) return candidates;

  for (let i = 0; i < MAX_TREES_PER_TILE; i++) {
    const swapIdx = i + Math.floor(Math.random() * (candidates.length - i));
    const tmp = candidates[i];
    candidates[i] = candidates[swapIdx];
    candidates[swapIdx] = tmp;
  }

  return candidates.slice(0, MAX_TREES_PER_TILE);
}

async function inferTile(
  tile: TileCoord,
  nextTile: TileCoord | undefined,
  requestedModelId: string,
  need2dMask: boolean
): Promise<void> {
  if (!session || requestedModelId !== activeModelId) return;

  // 立刻启动下一张瓦片的后台预取，与本次推理完全并行
  startPrefetch(nextTile);

  const bitmap = await acquireTileBitmap(tile);
  if (!session || requestedModelId !== activeModelId) {
    bitmap.close();
    return;
  }

  let rgbaData: Uint8ClampedArray;
  try {
    rgbaData = prepareTensorFromBitmap(bitmap);
  } finally {
    bitmap.close();
  }

  const inputTensor = new ort.Tensor('float32', sharedTensorData, [
    1,
    3,
    INPUT_SIZE,
    INPUT_SIZE,
  ]);

  const startMs = performance.now();
  const outputs = await session.run({ pixel_values: inputTensor });
  const inferenceMs = performance.now() - startMs;

  const logitsTensor = outputs.logits;
  const [, numChannels, outH, outW] = logitsTensor.dims;
  const logitsData = logitsTensor.data as Float32Array;

  const { classMap, buildingMask, heightMapM } = decodeLogitsFast(
    logitsData,
    numChannels,
    outH,
    outW
  );

  inputTensor.dispose();
  logitsTensor.dispose();

  const width = WORK_MASK_SIZE;
  const height = WORK_MASK_SIZE;
  const key = tileKey(tile);
  const corners = tileToBounds(tile);
  const tileGeoBounds: GeoBounds = {
    west: corners[0][0],
    north: corners[0][1],
    east: corners[1][0],
    south: corners[2][1],
  };
  // 3D 模式下跳过 PNG 编码，每张瓦片再省 ~20ms
  const pngBlob = need2dMask ? await renderMaskPng(classMap, height, width) : null;

  // 1. 建筑（128x128 极速轮廓 + 512x512 神经网络边界切分 + 单遍联合采样屋顶颜色与楼高）
  const buildingPolys = extractPolygonsFromMask(
    buildingMask,
    width,
    height,
    tile,
    MIN_BUILDING_AREA_M2,
    0.000014
  );
  const buildings: BuildingFeature[] = buildingPolys.map(
    ({ feature, area, outerPixelRing, touchesEdge }) => {
      const regularized = regularizeBuildingPolygon(feature, 100);
      const { color, heightM } = buildingMask
        ? sampleRoofColorAndHeight(
            outerPixelRing,
            buildingMask,
            heightMapM,
            width,
            height,
            rgbaData,
            area
          )
        : { color: '#dfd9ce', heightM: 6.0 };
      return {
        type: 'Feature',
        geometry: regularized.geometry,
        properties: {
          height: heightM,
          area: Math.round(area),
          color,
          tileKey: key,
          touchesEdge,
        },
      };
    }
  );

  // 2. 主干道 / 道路（边界钉死平滑，避免跨瓦片接缝内缩）
  const rawMajorRoad = buildBinaryMask(classMap, schema.roadMajorId);
  const connMajorRoad = rawMajorRoad
    ? directionalCloseRoadMask(rawMajorRoad, width, height, 4)
    : null;
  const majorRoads: RoadFeature[] = extractPolygonsFromMask(
    connMajorRoad,
    width,
    height,
    tile,
    MIN_ROAD_AREA_M2,
    0.000016
  ).map(({ feature, area, touchesEdge }) => ({
    type: 'Feature',
    geometry: smoothPolygon(feature, 1, 25, tileGeoBounds).geometry,
    properties: { area: Math.round(area), tileKey: key, touchesEdge },
  }));

  // 3. 支路（若模型包含）
  const rawMinorRoad = buildBinaryMask(classMap, schema.roadMinorId);
  const connMinorRoad = rawMinorRoad
    ? directionalCloseRoadMask(rawMinorRoad, width, height, 3)
    : null;
  const minorRoads: RoadFeature[] = extractPolygonsFromMask(
    connMinorRoad,
    width,
    height,
    tile,
    MIN_ROAD_AREA_M2,
    0.000016
  ).map(({ feature, area, touchesEdge }) => ({
    type: 'Feature',
    geometry: smoothPolygon(feature, 1, 20, tileGeoBounds).geometry,
    properties: { area: Math.round(area), tileKey: key, touchesEdge },
  }));

  // 4. 铁路
  const rawRailway = buildBinaryMask(classMap, schema.railwayId);
  const connRailway = rawRailway
    ? directionalCloseRoadMask(rawRailway, width, height, 4)
    : null;
  const railways: RailwayFeature[] = extractPolygonsFromMask(
    connRailway,
    width,
    height,
    tile,
    MIN_RAILWAY_AREA_M2,
    0.000016
  ).map(({ feature, area, touchesEdge }) => ({
    type: 'Feature',
    geometry: smoothPolygon(feature, 1, 20, tileGeoBounds).geometry,
    properties: { area: Math.round(area), tileKey: key, touchesEdge },
  }));

  // 5. 水体（边界钉死平滑，确保上下瓦片河道严丝合缝）
  const rawWater = buildBinaryMask(classMap, schema.waterId);
  const connWater = rawWater ? closeBinaryMask(rawWater, width, height, 2, 2) : null;
  const water: WaterFeature[] = extractPolygonsFromMask(
    connWater,
    width,
    height,
    tile,
    MIN_WATER_AREA_M2,
    0.000016
  ).map(({ feature, area, touchesEdge }) => ({
    type: 'Feature',
    geometry: smoothPolygon(feature, 1, 30, tileGeoBounds).geometry,
    properties: { area: Math.round(area), tileKey: key, touchesEdge },
  }));

  // 6. 草坪（边界钉死平滑）
  const rawGrass = buildBinaryMask(classMap, schema.grassId);
  const cleanGrass = rawGrass ? closeBinaryMask(rawGrass, width, height, 1, 1) : null;
  const grass: GrassFeature[] = extractPolygonsFromMask(
    cleanGrass,
    width,
    height,
    tile,
    MIN_GRASS_AREA_M2,
    0.000016
  ).map(({ feature, area, touchesEdge }) => ({
    type: 'Feature',
    geometry: smoothPolygon(feature, 1, 25, tileGeoBounds).geometry,
    properties: { area: Math.round(area), tileKey: key, touchesEdge },
  }));

  // 7. 农田
  const rawAgri = buildBinaryMask(classMap, schema.farmlandId);
  const agriculture: AgricultureFeature[] = extractPolygonsFromMask(
    rawAgri,
    width,
    height,
    tile,
    MIN_AGRI_AREA_M2,
    0.000018
  ).map(({ feature, area }) => ({
    type: 'Feature',
    geometry: feature.geometry,
    properties: { area: Math.round(area), tileKey: key },
  }));

  // 8. 操场 / 广场
  const rawPlaza = buildBinaryMask(classMap, schema.plazaId);
  const plazas: PlazaFeature[] = extractPolygonsFromMask(
    rawPlaza,
    width,
    height,
    tile,
    MIN_PLAZA_AREA_M2,
    0.000016
  ).map(({ feature, area }) => ({
    type: 'Feature',
    geometry: feature.geometry,
    properties: { area: Math.round(area), tileKey: key },
  }));

  // 9. 树木
  const treePoints = sampleTreePoints(classMap, rgbaData, width, height, tile);

  self.postMessage({
    type: 'result',
    modelId: activeModelId,
    tile,
    pngBlob,
    buildings,
    majorRoads,
    minorRoads,
    railways,
    water,
    grass,
    agriculture,
    plazas,
    treePoints,
    inferenceMs,
    backend: activeBackend,
  } satisfies WorkerResponse);
}

self.addEventListener('message', async (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  try {
    if (req.type === 'init' || req.type === 'switchModel') {
      await loadModel(req.spec);
    } else if (req.type === 'infer') {
      await inferTile(req.tile, req.nextTile, req.modelId, req.need2dMask);
    }
  } catch (err) {
    self.postMessage({
      type: 'error',
      tile: req.type === 'infer' ? req.tile : undefined,
      modelId: req.type === 'infer' ? req.modelId : req.spec.id,
      message: err instanceof Error ? err.message : String(err),
    } satisfies WorkerResponse);
  }
});
