import type maplibregl from 'maplibre-gl';

export interface TileCoord {
  x: number;
  y: number;
  z: number;
}

export type ImageCoordinates = [
  [number, number],
  [number, number],
  [number, number],
  [number, number],
];

const MAX_MERCATOR_LAT = 85.05112877980659;

function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max);
}

function lonToTileX(lon: number, zoom: number): number {
  const n = 2 ** zoom;
  const x = Math.floor(((lon + 180) / 360) * n);
  return clamp(x, 0, n - 1);
}

function latToTileY(lat: number, zoom: number): number {
  const clampedLat = clamp(lat, -MAX_MERCATOR_LAT, MAX_MERCATOR_LAT);
  const latRad = (clampedLat * Math.PI) / 180;
  const n = 2 ** zoom;
  const y = Math.floor(
    ((1 - Math.log(Math.tan(latRad) + 1 / Math.cos(latRad)) / Math.PI) / 2) * n
  );
  return clamp(y, 0, n - 1);
}

export function tileXToLon(x: number, zoom: number): number {
  return (x / 2 ** zoom) * 360 - 180;
}

export function tileYToLat(y: number, zoom: number): number {
  const n = Math.PI - (2 * Math.PI * y) / 2 ** zoom;
  return (Math.atan(Math.sinh(n)) * 180) / Math.PI;
}

/**
 * 将瓦片内的局部像素坐标 (px, py) 通过 Web Mercator 反投影公式精准转换为经纬度 [lng, lat]
 */
export function tilePixelToLngLat(
  tile: TileCoord,
  px: number,
  py: number,
  width: number,
  height: number
): [number, number] {
  const normX = tile.x + px / width;
  const normY = tile.y + py / height;
  return [tileXToLon(normX, tile.z), tileYToLat(normY, tile.z)];
}

export function tileKey(tile: TileCoord): string {
  return `${tile.z}/${tile.x}/${tile.y}`;
}

/**
 * 将瓦片 XYZ 坐标转换为 MapLibre image Source 所需的四角经纬度坐标：
 * [左上, 右上, 右下, 左下]
 */
export function tileToBounds(tile: TileCoord): ImageCoordinates {
  const west = tileXToLon(tile.x, tile.z);
  const east = tileXToLon(tile.x + 1, tile.z);
  const north = tileYToLat(tile.y, tile.z);
  const south = tileYToLat(tile.y + 1, tile.z);

  return [
    [west, north],
    [east, north],
    [east, south],
    [west, south],
  ];
}

export function tileCenter(tile: TileCoord): [number, number] {
  const west = tileXToLon(tile.x, tile.z);
  const east = tileXToLon(tile.x + 1, tile.z);
  const north = tileYToLat(tile.y, tile.z);
  const south = tileYToLat(tile.y + 1, tile.z);
  return [(west + east) / 2, (north + south) / 2];
}

/**
 * 计算当前地图视野范围内指定缩放级别（默认 Zoom=16）的所有 XYZ 瓦片坐标。
 */
export function getVisibleTiles(
  map: maplibregl.Map,
  targetZoom = 16
): TileCoord[] {
  const bounds = map.getBounds();
  const west = bounds.getWest();
  const east = bounds.getEast();
  const south = bounds.getSouth();
  const north = bounds.getNorth();

  const minX = lonToTileX(west, targetZoom);
  const maxX = lonToTileX(east, targetZoom);
  // Web Mercator Y 轴自北向南递增
  const minY = latToTileY(north, targetZoom);
  const maxY = latToTileY(south, targetZoom);

  const tiles: TileCoord[] = [];
  for (let x = minX; x <= maxX; x++) {
    for (let y = minY; y <= maxY; y++) {
      tiles.push({ x, y, z: targetZoom });
    }
  }

  return tiles;
}
