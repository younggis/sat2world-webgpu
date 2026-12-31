import maplibregl from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import type { FeatureCollection, Polygon } from 'geojson';
import './style.css';
import { ThreeTreeLayer } from './layers/ThreeTreeLayer';
import { registerSmoothDemProtocol } from './utils/smoothDem';
import {
  getVisibleTiles,
  tileCenter,
  tileKey,
  tileToBounds,
  type TileCoord,
} from './utils/tiles';
import type {
  AgricultureFeature,
  AreaFeatureProperties,
  BuildingFeature,
  BuildingProperties,
  GrassFeature,
  InferenceBackend,
  ModelSpec,
  PlazaFeature,
  RailwayFeature,
  RoadFeature,
  TreePoint,
  WaterFeature,
  WorkerRequest,
  WorkerResponse,
} from './workers/aiWorker';
import type {
  MergeWorkerRequest,
  MergeWorkerResponse,
} from './workers/mergeWorker';

type DisplayMode = '3d' | '2d';

interface CachedTileResult {
  imageUrl: string | null;
  buildings: BuildingFeature[];
  majorRoads: RoadFeature[];
  minorRoads: RoadFeature[];
  railways: RailwayFeature[];
  water: WaterFeature[];
  grass: GrassFeature[];
  agriculture: AgricultureFeature[];
  plazas: PlazaFeature[];
  treePoints: TreePoint[];
}

interface WorkerSlot {
  worker: Worker;
  ready: boolean;
  busy: boolean;
  inFlightKey: string | null;
}

const ACTIVE_MODEL_SPEC: ModelSpec = {
  id: 'sichuan_v4',
  modelUrl: '/models/v4/remote_sensing_seg.onnx',
  labelsUrl: '/models/v4/labels.json',
};
const INITIAL_CENTER: [number, number] = [104.066, 30.657]; // 成都核心区（天府广场 / 锦江）
const INITIAL_ZOOM = 16.3;
const INITIAL_PITCH = 60;
const MIN_AI_ZOOM = 15.8;
const TARGET_TILE_ZOOM = 17;
const MOVE_THROTTLE_MS = 250;
const SEAM_MERGE_IDLE_MS = 450; // 首屏零等待即时显示，视野稳定 450ms 后再后台悄悄融合接缝
const MAX_TILES_PER_VIEWPORT = 12; // 聚焦视野中心 12 张核心瓦片，确保 1~2 秒内铺满整屏
const WORKER_CONCURRENCY = 1;
const MAX_LRU_CACHE_TILES = 250;

registerSmoothDemProtocol();

const AGRI_SOURCE_ID = 'ai-agri-source';
const AGRI_LAYER_ID = 'ai-agri-layer';
const GRASS_SOURCE_ID = 'ai-grass-source';
const GRASS_LAYER_ID = 'ai-grass-layer';
const PLAZA_SOURCE_ID = 'ai-plaza-source';
const PLAZA_LAYER_ID = 'ai-plaza-layer';
const WATER_SOURCE_ID = 'ai-water-source';
const WATER_LAYER_ID = 'ai-water-layer';
const WATER_SHORE_LAYER_ID = 'ai-water-shore-layer';
const MINOR_ROADS_SOURCE_ID = 'ai-roads-minor-source';
const MINOR_ROADS_LAYER_ID = 'ai-roads-minor-layer';
const MAJOR_ROADS_SOURCE_ID = 'ai-roads-major-source';
const MAJOR_ROADS_LAYER_ID = 'ai-roads-major-layer';
const MAJOR_ROADS_OUTLINE_LAYER_ID = 'ai-roads-major-outline-layer';
const RAILWAY_SOURCE_ID = 'ai-railway-source';
const RAILWAY_LAYER_ID = 'ai-railway-layer';
const RAILWAY_TRACK_LAYER_ID = 'ai-railway-track-layer';
const BUILDINGS_SOURCE_ID = 'ai-buildings-source';
const BUILDINGS_LAYER_ID = 'ai-buildings-layer';

const VECTOR_3D_LAYER_IDS = [
  AGRI_LAYER_ID,
  GRASS_LAYER_ID,
  PLAZA_LAYER_ID,
  WATER_LAYER_ID,
  WATER_SHORE_LAYER_ID,
  MINOR_ROADS_LAYER_ID,
  MAJOR_ROADS_LAYER_ID,
  MAJOR_ROADS_OUTLINE_LAYER_ID,
  RAILWAY_LAYER_ID,
  RAILWAY_TRACK_LAYER_ID,
  BUILDINGS_LAYER_ID,
] as const;

const map = new maplibregl.Map({
  container: 'map',
  center: INITIAL_CENTER,
  zoom: INITIAL_ZOOM,
  pitch: INITIAL_PITCH,
  maxPitch: 85,
  style: {
    version: 8,
    sources: {
      'esri-satellite': {
        type: 'raster',
        tiles: [
          'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        ],
        tileSize: 256,
        maxzoom: 19,
        attribution: 'Tiles &copy; Esri',
      },
      'terrain-dem': {
        type: 'raster-dem',
        tiles: ['smooth-dem://{z}/{x}/{y}'],
        encoding: 'terrarium',
        tileSize: 256,
        maxzoom: 15,
      },
    },
    layers: [
      {
        id: 'esri-satellite-layer',
        type: 'raster',
        source: 'esri-satellite',
      },
    ],
    terrain: {
      source: 'terrain-dem',
      exaggeration: 1.0,
    },
  },
});

map.addControl(
  new maplibregl.NavigationControl({ visualizePitch: true }),
  'top-right'
);

const treeLayer = new ThreeTreeLayer(INITIAL_CENTER);

// Debug panel elements
const zoomValueEl = document.getElementById('zoom-value') as HTMLSpanElement;
const tileCountEl = document.getElementById(
  'tile-count-value'
) as HTMLSpanElement;
const backendBadgeEl = document.getElementById(
  'backend-badge'
) as HTMLSpanElement;
const backendValueEl = document.getElementById(
  'backend-value'
) as HTMLSpanElement;
const avgLatencyEl = document.getElementById(
  'avg-latency-value'
) as HTMLSpanElement;
const cacheCountEl = document.getElementById(
  'cache-count-value'
) as HTMLSpanElement;
const buildingCountEl = document.getElementById(
  'building-count-value'
) as HTMLSpanElement;
const treeCountEl = document.getElementById(
  'tree-count-value'
) as HTMLSpanElement;
const mode3dBtn = document.getElementById('mode-3d-btn') as HTMLButtonElement;
const mode2dBtn = document.getElementById('mode-2d-btn') as HTMLButtonElement;
const aiToggleBtn = document.getElementById(
  'ai-toggle-btn'
) as HTMLButtonElement;
const aiToggleText = document.getElementById(
  'ai-toggle-text'
) as HTMLSpanElement;

// Pipeline state
let aiModelingEnabled = true;
let displayMode: DisplayMode = '3d';
let mapLoaded = false;
let lastMoveScheduleTime = 0;
let moveThrottleTimer: number | null = null;

// LRU cache & per-tile GeoJSON stores
const tileCache = new Map<string, CachedTileResult>();
const buildingFeaturesByTile = new Map<string, BuildingFeature[]>();
const majorRoadFeaturesByTile = new Map<string, RoadFeature[]>();
const minorRoadFeaturesByTile = new Map<string, RoadFeature[]>();
const railwayFeaturesByTile = new Map<string, RailwayFeature[]>();
const waterFeaturesByTile = new Map<string, WaterFeature[]>();
const grassFeaturesByTile = new Map<string, GrassFeature[]>();
const agriFeaturesByTile = new Map<string, AgricultureFeature[]>();
const plazaFeaturesByTile = new Map<string, PlazaFeature[]>();
const addedMaskLayerIds = new Set<string>();
let pendingQueue: TileCoord[] = [];

// Inference latency tracking
let totalInferenceMs = 0;
let inferenceCount = 0;

function updateCacheCountUI(): void {
  cacheCountEl.textContent = `${tileCache.size} / ${MAX_LRU_CACHE_TILES}`;
}

function setBackendUI(backend: InferenceBackend): void {
  backendBadgeEl.textContent = backend;
  backendBadgeEl.classList.remove('loading', 'webgpu', 'wasm');
  backendBadgeEl.classList.add(backend === 'WebGPU' ? 'webgpu' : 'wasm');

  backendValueEl.textContent = backend;
  backendValueEl.classList.remove('muted');
}

function touchCacheEntry(key: string): CachedTileResult | undefined {
  const existing = tileCache.get(key);
  if (!existing) return undefined;
  tileCache.delete(key);
  tileCache.set(key, existing);
  return existing;
}

function removeTileResources(key: string): void {
  const cached = tileCache.get(key);
  if (cached) {
    if (cached.imageUrl) URL.revokeObjectURL(cached.imageUrl);
    tileCache.delete(key);
  }

  const layerId = `ai-mask-layer-${key}`;
  const sourceId = `ai-mask-src-${key}`;
  if (mapLoaded) {
    if (map.getLayer(layerId)) map.removeLayer(layerId);
    if (map.getSource(sourceId)) map.removeSource(sourceId);
  }
  addedMaskLayerIds.delete(layerId);

  buildingFeaturesByTile.delete(key);
  majorRoadFeaturesByTile.delete(key);
  minorRoadFeaturesByTile.delete(key);
  railwayFeaturesByTile.delete(key);
  waterFeaturesByTile.delete(key);
  grassFeaturesByTile.delete(key);
  agriFeaturesByTile.delete(key);
  plazaFeaturesByTile.delete(key);
  treeLayer.removeTileTrees(key);
}

function putCacheEntry(key: string, entry: CachedTileResult): void {
  if (tileCache.has(key)) tileCache.delete(key);
  tileCache.set(key, entry);

  let evicted = false;
  while (tileCache.size > MAX_LRU_CACHE_TILES) {
    const oldestKey = tileCache.keys().next().value;
    if (!oldestKey) break;
    removeTileResources(oldestKey);
    evicted = true;
  }

  if (evicted) {
    syncVectorSources();
    treeCountEl.textContent = String(treeLayer.getTreeCount());
  }
  updateCacheCountUI();
}

function addEmptyGeoJsonSource(sourceId: string): void {
  if (!map.getSource(sourceId)) {
    const empty: FeatureCollection<Polygon, AreaFeatureProperties> = {
      type: 'FeatureCollection',
      features: [],
    };
    map.addSource(sourceId, { type: 'geojson', data: empty });
  }
}

function initVectorAnd3DLayers(): void {
  const vis = aiModelingEnabled && displayMode === '3d' ? 'visible' : 'none';

  // 1. 农田 / 耕地
  addEmptyGeoJsonSource(AGRI_SOURCE_ID);
  if (!map.getLayer(AGRI_LAYER_ID)) {
    map.addLayer({
      id: AGRI_LAYER_ID,
      type: 'fill',
      source: AGRI_SOURCE_ID,
      layout: { visibility: vis },
      paint: { 'fill-color': '#a3e635', 'fill-opacity': 0.45 },
    });
  }

  // 2. 草坪 / 公园绿地
  addEmptyGeoJsonSource(GRASS_SOURCE_ID);
  if (!map.getLayer(GRASS_LAYER_ID)) {
    map.addLayer({
      id: GRASS_LAYER_ID,
      type: 'fill',
      source: GRASS_SOURCE_ID,
      layout: { visibility: vis },
      paint: { 'fill-color': '#5d9b26', 'fill-opacity': 0.66 },
    });
  }

  // 3. 操场 / 广场 / 停车场
  addEmptyGeoJsonSource(PLAZA_SOURCE_ID);
  if (!map.getLayer(PLAZA_LAYER_ID)) {
    map.addLayer({
      id: PLAZA_LAYER_ID,
      type: 'fill',
      source: PLAZA_SOURCE_ID,
      layout: { visibility: vis },
      paint: { 'fill-color': '#a8a29e', 'fill-opacity': 0.52 },
    });
  }

  // 4. 水体 + 柔和浅蓝岸线晕边
  addEmptyGeoJsonSource(WATER_SOURCE_ID);
  if (!map.getLayer(WATER_LAYER_ID)) {
    map.addLayer({
      id: WATER_LAYER_ID,
      type: 'fill',
      source: WATER_SOURCE_ID,
      layout: { visibility: vis },
      paint: { 'fill-color': '#1d6fa5', 'fill-opacity': 0.8 },
    });
  }
  if (!map.getLayer(WATER_SHORE_LAYER_ID)) {
    map.addLayer({
      id: WATER_SHORE_LAYER_ID,
      type: 'line',
      source: WATER_SOURCE_ID,
      layout: { visibility: vis, 'line-join': 'round', 'line-cap': 'round' },
      paint: {
        'line-color': '#7dd3fc',
        'line-width': 1.6,
        'line-blur': 1.5,
        'line-opacity': 0.45,
      },
    });
  }

  // 5. 支路 / 小区路（中性浅沥青灰）
  addEmptyGeoJsonSource(MINOR_ROADS_SOURCE_ID);
  if (!map.getLayer(MINOR_ROADS_LAYER_ID)) {
    map.addLayer({
      id: MINOR_ROADS_LAYER_ID,
      type: 'fill',
      source: MINOR_ROADS_SOURCE_ID,
      layout: { visibility: vis },
      paint: { 'fill-color': '#4a5058', 'fill-opacity': 0.85 },
    });
  }

  // 6. 主干道 / 高速 / 快速路（中性深沥青灰）
  addEmptyGeoJsonSource(MAJOR_ROADS_SOURCE_ID);
  if (!map.getLayer(MAJOR_ROADS_LAYER_ID)) {
    map.addLayer({
      id: MAJOR_ROADS_LAYER_ID,
      type: 'fill',
      source: MAJOR_ROADS_SOURCE_ID,
      layout: { visibility: vis },
      paint: { 'fill-color': '#30353c', 'fill-opacity': 0.93 },
    });
  }
  if (!map.getLayer(MAJOR_ROADS_OUTLINE_LAYER_ID)) {
    map.addLayer({
      id: MAJOR_ROADS_OUTLINE_LAYER_ID,
      type: 'line',
      source: MAJOR_ROADS_SOURCE_ID,
      layout: { visibility: vis, 'line-join': 'round', 'line-cap': 'round' },
      paint: {
        'line-color': '#717882',
        'line-width': 1.1,
        'line-blur': 0.4,
        'line-opacity': 0.62,
      },
    });
  }

  // 7. 铁路 / 轨交
  addEmptyGeoJsonSource(RAILWAY_SOURCE_ID);
  if (!map.getLayer(RAILWAY_LAYER_ID)) {
    map.addLayer({
      id: RAILWAY_LAYER_ID,
      type: 'fill',
      source: RAILWAY_SOURCE_ID,
      layout: { visibility: vis },
      paint: { 'fill-color': '#475569', 'fill-opacity': 0.88 },
    });
  }
  if (!map.getLayer(RAILWAY_TRACK_LAYER_ID)) {
    map.addLayer({
      id: RAILWAY_TRACK_LAYER_ID,
      type: 'line',
      source: RAILWAY_SOURCE_ID,
      layout: { visibility: vis },
      paint: {
        'line-color': '#f59e0b',
        'line-width': 1.2,
        'line-dasharray': [2, 2],
        'line-opacity': 0.75,
      },
    });
  }

  // 8. 3D 建筑（神经网络边界切分 + 直角规整 + 阴影反演高度 + 屋顶真实色彩）
  if (!map.getSource(BUILDINGS_SOURCE_ID)) {
    const emptyBuildings: FeatureCollection<Polygon, BuildingProperties> = {
      type: 'FeatureCollection',
      features: [],
    };
    map.addSource(BUILDINGS_SOURCE_ID, {
      type: 'geojson',
      data: emptyBuildings,
    });
  }
  if (!map.getLayer(BUILDINGS_LAYER_ID)) {
    map.addLayer({
      id: BUILDINGS_LAYER_ID,
      type: 'fill-extrusion',
      source: BUILDINGS_SOURCE_ID,
      layout: { visibility: vis },
      paint: {
        'fill-extrusion-color': ['coalesce', ['get', 'color'], '#ece9e1'],
        'fill-extrusion-height': ['get', 'height'],
        'fill-extrusion-base': 0,
        'fill-extrusion-opacity': 0.92,
        'fill-extrusion-vertical-gradient': true,
      },
    });
  }

  // 9. Three.js 3D 立体密林
  if (!map.getLayer(treeLayer.id)) {
    map.addLayer(treeLayer);
    treeLayer.setVisible(aiModelingEnabled && displayMode === '3d');
  }
}

function setGeoJsonSourceData<T extends GeoJSON.Feature>(
  sourceId: string,
  mapStore: Map<string, T[]>
): number {
  const features: T[] = [];
  for (const list of mapStore.values()) features.push(...list);
  (map.getSource(sourceId) as maplibregl.GeoJSONSource | undefined)?.setData({
    type: 'FeatureCollection',
    features,
  });
  return features.length;
}

const mergeWorker = new Worker(
  new URL('./workers/mergeWorker.ts', import.meta.url),
  { type: 'module' }
);
let mergeVersion = 0;
let seamMergeIdleTimer: number | null = null;
let mergeInFlight = false;
let mergeDirtyAfterFlight = false;

mergeWorker.addEventListener(
  'message',
  (event: MessageEvent<MergeWorkerResponse>) => {
    const res = event.data;
    mergeInFlight = false;

    if (mapLoaded && res.version === mergeVersion) {
      (
        map.getSource(BUILDINGS_SOURCE_ID) as
          | maplibregl.GeoJSONSource
          | undefined
      )?.setData({ type: 'FeatureCollection', features: res.buildings });
      buildingCountEl.textContent = String(res.buildings.length);

      (
        map.getSource(MAJOR_ROADS_SOURCE_ID) as
          | maplibregl.GeoJSONSource
          | undefined
      )?.setData({ type: 'FeatureCollection', features: res.majorRoads });

      (
        map.getSource(MINOR_ROADS_SOURCE_ID) as
          | maplibregl.GeoJSONSource
          | undefined
      )?.setData({ type: 'FeatureCollection', features: res.minorRoads });

      (
        map.getSource(RAILWAY_SOURCE_ID) as maplibregl.GeoJSONSource | undefined
      )?.setData({ type: 'FeatureCollection', features: res.railways });

      (
        map.getSource(WATER_SOURCE_ID) as maplibregl.GeoJSONSource | undefined
      )?.setData({ type: 'FeatureCollection', features: res.water });

      (
        map.getSource(GRASS_SOURCE_ID) as maplibregl.GeoJSONSource | undefined
      )?.setData({ type: 'FeatureCollection', features: res.grass });
    }

    if (mergeDirtyAfterFlight) {
      mergeDirtyAfterFlight = false;
      scheduleLazySeamMerge();
    }
  }
);

/**
 * 零等待即时渲染：每完成 1 张瓦片立刻直接推上地图（< 2ms），无需等待后台 turf.union
 */
function flushRawVectorsImmediately(): void {
  if (!mapLoaded) return;
  // 使正在飞行中的旧接缝融合结果作废，避免旧合并覆盖刚到达的新瓦片
  mergeVersion += 1;

  const buildingCount = setGeoJsonSourceData(
    BUILDINGS_SOURCE_ID,
    buildingFeaturesByTile
  );
  buildingCountEl.textContent = String(buildingCount);

  setGeoJsonSourceData(MAJOR_ROADS_SOURCE_ID, majorRoadFeaturesByTile);
  setGeoJsonSourceData(MINOR_ROADS_SOURCE_ID, minorRoadFeaturesByTile);
  setGeoJsonSourceData(RAILWAY_SOURCE_ID, railwayFeaturesByTile);
  setGeoJsonSourceData(WATER_SOURCE_ID, waterFeaturesByTile);
  setGeoJsonSourceData(GRASS_SOURCE_ID, grassFeaturesByTile);
  setGeoJsonSourceData(AGRI_SOURCE_ID, agriFeaturesByTile);
  setGeoJsonSourceData(PLAZA_SOURCE_ID, plazaFeaturesByTile);
}

function dispatchSeamMergeJob(): void {
  if (!mapLoaded) return;
  if (mergeInFlight) {
    mergeDirtyAfterFlight = true;
    return;
  }

  mergeInFlight = true;
  mergeVersion += 1;

  const collect = <T>(m: Map<string, T[]>): T[] => {
    const out: T[] = [];
    for (const list of m.values()) out.push(...list);
    return out;
  };

  const req: MergeWorkerRequest = {
    version: mergeVersion,
    buildings: collect(buildingFeaturesByTile),
    majorRoads: collect(majorRoadFeaturesByTile),
    minorRoads: collect(minorRoadFeaturesByTile),
    railways: collect(railwayFeaturesByTile),
    water: collect(waterFeaturesByTile),
    grass: collect(grassFeaturesByTile),
  };
  mergeWorker.postMessage(req);
}

/**
 * 延迟后台接缝融合：在视野所有新瓦片加载完毕并安静 450ms 后，才在后台润色跨瓦片接缝
 */
function scheduleLazySeamMerge(): void {
  if (!mapLoaded) return;
  if (seamMergeIdleTimer !== null) {
    window.clearTimeout(seamMergeIdleTimer);
  }
  seamMergeIdleTimer = window.setTimeout(() => {
    seamMergeIdleTimer = null;
    dispatchSeamMergeJob();
  }, SEAM_MERGE_IDLE_MS);
}

function syncVectorSources(): void {
  flushRawVectorsImmediately();
  scheduleLazySeamMerge();
}

function addOrShowTileMaskOverlay(tile: TileCoord, imageUrl: string): void {
  if (!mapLoaded) return;

  const key = tileKey(tile);
  const sourceId = `ai-mask-src-${key}`;
  const layerId = `ai-mask-layer-${key}`;

  if (!map.getSource(sourceId)) {
    map.addSource(sourceId, {
      type: 'image',
      url: imageUrl,
      coordinates: tileToBounds(tile),
    });
  }

  if (!map.getLayer(layerId)) {
    const beforeId = map.getLayer(AGRI_LAYER_ID) ? AGRI_LAYER_ID : undefined;
    map.addLayer(
      {
        id: layerId,
        type: 'raster',
        source: sourceId,
        layout: {
          visibility:
            aiModelingEnabled && displayMode === '2d' ? 'visible' : 'none',
        },
        paint: {
          'raster-opacity': 0.8,
          'raster-fade-duration': 150,
        },
      },
      beforeId
    );
    addedMaskLayerIds.add(layerId);
  }
}

function applyLayerVisibility(): void {
  if (!mapLoaded) return;

  const show3d = aiModelingEnabled && displayMode === '3d';
  const show2d = aiModelingEnabled && displayMode === '2d';

  for (const id of VECTOR_3D_LAYER_IDS) {
    if (map.getLayer(id)) {
      map.setLayoutProperty(id, 'visibility', show3d ? 'visible' : 'none');
    }
  }
  treeLayer.setVisible(show3d);

  for (const layerId of addedMaskLayerIds) {
    if (map.getLayer(layerId)) {
      map.setLayoutProperty(layerId, 'visibility', show2d ? 'visible' : 'none');
    }
  }
}

function setDisplayMode(mode: DisplayMode): void {
  displayMode = mode;
  mode3dBtn.classList.toggle('active', mode === '3d');
  mode3dBtn.setAttribute('aria-pressed', String(mode === '3d'));
  mode2dBtn.classList.toggle('active', mode === '2d');
  mode2dBtn.setAttribute('aria-pressed', String(mode === '2d'));
  applyLayerVisibility();
}

const workerPool: WorkerSlot[] = [];

function isTileInFlight(key: string): boolean {
  return workerPool.some((slot) => slot.inFlightKey === key);
}

function attachCachedTile(
  tile: TileCoord,
  key: string,
  cached: CachedTileResult
): boolean {
  if (cached.imageUrl) {
    addOrShowTileMaskOverlay(tile, cached.imageUrl);
  }
  if (!buildingFeaturesByTile.has(key)) {
    buildingFeaturesByTile.set(key, cached.buildings);
    majorRoadFeaturesByTile.set(key, cached.majorRoads);
    minorRoadFeaturesByTile.set(key, cached.minorRoads);
    railwayFeaturesByTile.set(key, cached.railways);
    waterFeaturesByTile.set(key, cached.water);
    grassFeaturesByTile.set(key, cached.grass);
    agriFeaturesByTile.set(key, cached.agriculture);
    plazaFeaturesByTile.set(key, cached.plazas);
    treeLayer.setTileTrees(key, cached.treePoints);
    treeCountEl.textContent = String(treeLayer.getTreeCount());
    return true;
  }
  return false;
}

function pumpWorkerPool(): void {
  if (!aiModelingEnabled) return;

  for (const slot of workerPool) {
    if (!slot.ready || slot.busy) continue;

    while (pendingQueue.length > 0) {
      const nextTile = pendingQueue.shift()!;
      const key = tileKey(nextTile);

      if (isTileInFlight(key)) continue;

      const cached = touchCacheEntry(key);
      if (cached) {
        if (attachCachedTile(nextTile, key, cached)) {
          syncVectorSources();
        }
        continue;
      }

      slot.busy = true;
      slot.inFlightKey = key;
      slot.worker.postMessage({
        type: 'infer',
        tile: nextTile,
        nextTile: pendingQueue[0],
        modelId: ACTIVE_MODEL_SPEC.id,
        need2dMask: displayMode === '2d',
      } satisfies WorkerRequest);
      break;
    }
  }
}

function createWorkerPool(): void {
  for (let i = 0; i < WORKER_CONCURRENCY; i++) {
    const worker = new Worker(
      new URL('./workers/aiWorker.ts', import.meta.url),
      { type: 'module' }
    );
    const slot: WorkerSlot = {
      worker,
      ready: false,
      busy: false,
      inFlightKey: null,
    };

    worker.addEventListener('message', (event: MessageEvent<WorkerResponse>) => {
      const res = event.data;

      if (res.type === 'ready') {
        slot.ready = true;
        setBackendUI(res.backend);
        scheduleVisibleTiles();
        return;
      }

      if (res.type === 'result') {
        const key = tileKey(res.tile);
        if (slot.inFlightKey === key) {
          slot.inFlightKey = null;
          slot.busy = false;
        }

        setBackendUI(res.backend);

        totalInferenceMs += res.inferenceMs;
        inferenceCount += 1;
        const avgMs = totalInferenceMs / inferenceCount;
        avgLatencyEl.textContent = `${avgMs.toFixed(1)} ms`;
        avgLatencyEl.classList.remove('muted');

        let cached = touchCacheEntry(key);
        if (!cached) {
          const imageUrl = res.pngBlob ? URL.createObjectURL(res.pngBlob) : null;
          cached = {
            imageUrl,
            buildings: res.buildings,
            majorRoads: res.majorRoads,
            minorRoads: res.minorRoads,
            railways: res.railways,
            water: res.water,
            grass: res.grass,
            agriculture: res.agriculture,
            plazas: res.plazas,
            treePoints: res.treePoints,
          };
          putCacheEntry(key, cached);
        }

        if (cached.imageUrl) {
          addOrShowTileMaskOverlay(res.tile, cached.imageUrl);
        }
        buildingFeaturesByTile.set(key, cached.buildings);
        majorRoadFeaturesByTile.set(key, cached.majorRoads);
        minorRoadFeaturesByTile.set(key, cached.minorRoads);
        railwayFeaturesByTile.set(key, cached.railways);
        waterFeaturesByTile.set(key, cached.water);
        grassFeaturesByTile.set(key, cached.grass);
        agriFeaturesByTile.set(key, cached.agriculture);
        plazaFeaturesByTile.set(key, cached.plazas);
        treeLayer.setTileTrees(key, cached.treePoints);
        treeCountEl.textContent = String(treeLayer.getTreeCount());
        syncVectorSources();

        pumpWorkerPool();
        return;
      }

      if (res.type === 'error') {
        console.error('[aiWorker error]', res.message);
        if (workerPool.every((w) => !w.ready)) {
          backendBadgeEl.textContent = 'Error';
          backendValueEl.textContent = '初始化失败';
        }
        if (res.tile && slot.inFlightKey === tileKey(res.tile)) {
          slot.inFlightKey = null;
          slot.busy = false;
          pumpWorkerPool();
        }
      }
    });

    workerPool.push(slot);
    worker.postMessage({
      type: 'init',
      spec: ACTIVE_MODEL_SPEC,
    } satisfies WorkerRequest);
  }
}

createWorkerPool();

function updateZoomDisplay(): void {
  zoomValueEl.textContent = map.getZoom().toFixed(2);
}

function scheduleVisibleTiles(): void {
  const zoom = map.getZoom();
  updateZoomDisplay();

  if (zoom < MIN_AI_ZOOM) {
    tileCountEl.textContent = `0 (Zoom < ${MIN_AI_ZOOM})`;
    tileCountEl.classList.add('muted');
    pendingQueue = [];
    return;
  }

  const visibleTiles = getVisibleTiles(map, TARGET_TILE_ZOOM);
  tileCountEl.textContent = String(visibleTiles.length);
  tileCountEl.classList.remove('muted');

  if (!aiModelingEnabled || !mapLoaded) return;

  const center = map.getCenter();
  const sortedTiles = [...visibleTiles].sort((a, b) => {
    const [ax, ay] = tileCenter(a);
    const [bx, by] = tileCenter(b);
    const da = (ax - center.lng) ** 2 + (ay - center.lat) ** 2;
    const db = (bx - center.lng) ** 2 + (by - center.lat) ** 2;
    return da - db;
  });

  const prioritized = sortedTiles.slice(0, MAX_TILES_PER_VIEWPORT);
  const uncached: TileCoord[] = [];
  let vectorsChanged = false;

  for (const tile of prioritized) {
    const key = tileKey(tile);
    const cached = touchCacheEntry(key);
    if (cached) {
      if (attachCachedTile(tile, key, cached)) {
        vectorsChanged = true;
      }
    } else if (!isTileInFlight(key)) {
      uncached.push(tile);
    }
  }

  if (vectorsChanged) {
    syncVectorSources();
  }

  pendingQueue = uncached;
  pumpWorkerPool();
}

function throttledScheduleOnMove(): void {
  updateZoomDisplay();
  const now = performance.now();
  const elapsed = now - lastMoveScheduleTime;

  if (elapsed >= MOVE_THROTTLE_MS) {
    lastMoveScheduleTime = now;
    scheduleVisibleTiles();
  } else if (moveThrottleTimer === null) {
    moveThrottleTimer = window.setTimeout(() => {
      moveThrottleTimer = null;
      lastMoveScheduleTime = performance.now();
      scheduleVisibleTiles();
    }, MOVE_THROTTLE_MS - elapsed);
  }
}

map.on('load', () => {
  mapLoaded = true;
  initVectorAnd3DLayers();
  scheduleVisibleTiles();
});
map.on('move', throttledScheduleOnMove);
map.on('moveend', () => {
  if (moveThrottleTimer !== null) {
    window.clearTimeout(moveThrottleTimer);
    moveThrottleTimer = null;
  }
  lastMoveScheduleTime = performance.now();
  scheduleVisibleTiles();
});

mode3dBtn.addEventListener('click', () => setDisplayMode('3d'));
mode2dBtn.addEventListener('click', () => setDisplayMode('2d'));

aiToggleBtn.addEventListener('click', () => {
  aiModelingEnabled = !aiModelingEnabled;
  aiToggleBtn.classList.toggle('active', aiModelingEnabled);
  aiToggleBtn.setAttribute('aria-pressed', String(aiModelingEnabled));
  aiToggleText.textContent = aiModelingEnabled
    ? '关闭 AI 实时建模'
    : '开启 AI 实时建模';

  applyLayerVisibility();
  if (aiModelingEnabled) {
    scheduleVisibleTiles();
  } else {
    pendingQueue = [];
  }
});
