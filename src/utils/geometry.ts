import * as turf from '@turf/turf';
import type { Feature, MultiPolygon, Polygon, Position } from 'geojson';

/**
 * 轻量二维局部投影（米制近似）：以多边形中心为原点，将经纬度转为局部平面米坐标 (x, y)
 */
function createLocalProjection(ring: Position[]) {
  let sumLng = 0;
  let sumLat = 0;
  const n = Math.max(1, ring.length - 1);
  for (let i = 0; i < n; i++) {
    sumLng += ring[i][0];
    sumLat += ring[i][1];
  }
  const lng0 = sumLng / n;
  const lat0 = sumLat / n;
  const mPerDegLat = 111320;
  const mPerDegLng = 111320 * Math.cos((lat0 * Math.PI) / 180);

  return {
    toXY: ([lng, lat]: Position): [number, number] => [
      (lng - lng0) * mPerDegLng,
      (lat - lat0) * mPerDegLat,
    ],
    toLngLat: ([x, y]: [number, number]): Position => [
      lng0 + x / mPerDegLng,
      lat0 + y / mPerDegLat,
    ],
  };
}

/**
 * 计算多边形的主朝向角（弧度，范围 [0, PI/2)），按边长加权直方图求主峰
 */
function estimateDominantAngle(pts: [number, number][]): number {
  const numBins = 90; // 每 1 度一个桶（覆盖 0~90°）
  const bins = new Float64Array(numBins);

  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const len = Math.hypot(dx, dy);
    if (len < 0.8) continue;

    let angle = Math.atan2(dy, dx) % (Math.PI / 2);
    if (angle < 0) angle += Math.PI / 2;

    const bin = Math.min(
      numBins - 1,
      Math.floor((angle / (Math.PI / 2)) * numBins)
    );
    // 高斯邻域平滑投票，避免边界跳动
    bins[bin] += len;
    bins[(bin + 1) % numBins] += len * 0.5;
    bins[(bin - 1 + numBins) % numBins] += len * 0.5;
  }

  let bestBin = 0;
  let bestWeight = -1;
  for (let i = 0; i < numBins; i++) {
    if (bins[i] > bestWeight) {
      bestWeight = bins[i];
      bestBin = i;
    }
  }

  return ((bestBin + 0.5) / numBins) * (Math.PI / 2);
}

/**
 * 对单个闭合环执行建筑主方向直角规整（Orthogonal Regularization）：
 * 消除 Marching Squares 45° 锯齿，将建筑边缘拉直并对齐为规整直边与直角
 */
export function regularizeBuildingRing(ring: Position[]): Position[] {
  if (ring.length < 5) return ring;

  const proj = createLocalProjection(ring);
  const openPts: [number, number][] = [];
  for (let i = 0; i < ring.length - 1; i++) {
    openPts.push(proj.toXY(ring[i]));
  }
  if (openPts.length < 3) return ring;

  const theta = estimateDominantAngle(openPts);
  const cosT = Math.cos(-theta);
  const sinT = Math.sin(-theta);

  // 旋转至主朝向局部坐标系 (u, v)
  const rot: [number, number][] = openPts.map(([x, y]) => [
    x * cosT - y * sinT,
    x * sinT + y * cosT,
  ]);

  // 将每条边分类为水平 (H)、垂直 (V) 或保留斜边 (D)
  type SegType = 'H' | 'V' | 'D';
  interface Seg {
    type: SegType;
    p0: [number, number];
    p1: [number, number];
    coord: number; // H 存平均 v，V 存平均 u
  }

  const SNAP_TAN = Math.tan((36 * Math.PI) / 180); // ±36° 以内吸附为正交直边
  const rawSegs: Seg[] = [];

  for (let i = 0; i < rot.length; i++) {
    const p0 = rot[i];
    const p1 = rot[(i + 1) % rot.length];
    const dx = p1[0] - p0[0];
    const dy = p1[1] - p0[1];
    const len = Math.hypot(dx, dy);
    if (len < 0.7) continue;

    const absDx = Math.abs(dx);
    const absDy = Math.abs(dy);

    if (absDy <= absDx * SNAP_TAN) {
      rawSegs.push({ type: 'H', p0, p1, coord: (p0[1] + p1[1]) / 2 });
    } else if (absDx <= absDy * SNAP_TAN) {
      rawSegs.push({ type: 'V', p0, p1, coord: (p0[0] + p1[0]) / 2 });
    } else {
      rawSegs.push({ type: 'D', p0, p1, coord: 0 });
    }
  }

  if (rawSegs.length < 3) return ring;

  // 剔除夹在两条正交边之间且长度 < 5.5m 的斜切倒角短边，还原利落的 90° 建筑直角
  const dechamfered: Seg[] = [];
  for (let i = 0; i < rawSegs.length; i++) {
    const seg = rawSegs[i];
    if (seg.type === 'D') {
      const len = Math.hypot(seg.p1[0] - seg.p0[0], seg.p1[1] - seg.p0[1]);
      const prev = rawSegs[(i - 1 + rawSegs.length) % rawSegs.length];
      const next = rawSegs[(i + 1) % rawSegs.length];
      if (len < 5.5 && prev.type !== 'D' && next.type !== 'D') {
        continue;
      }
    }
    dechamfered.push(seg);
  }

  if (dechamfered.length < 3) return ring;

  // 合并相邻同方向的共线 H/V 边（消除阶梯碎段与 < 2.2m 的微小墙面凸起）
  const merged: Seg[] = [];
  for (const seg of dechamfered) {
    const prev = merged[merged.length - 1];
    if (
      prev &&
      prev.type === seg.type &&
      (seg.type === 'H' || seg.type === 'V')
    ) {
      const prevLen = Math.hypot(
        prev.p1[0] - prev.p0[0],
        prev.p1[1] - prev.p0[1]
      );
      const curLen = Math.hypot(
        seg.p1[0] - seg.p0[0],
        seg.p1[1] - seg.p0[1]
      );
      prev.coord =
        (prev.coord * prevLen + seg.coord * curLen) /
        Math.max(1e-6, prevLen + curLen);
      prev.p1 = seg.p1;
    } else {
      merged.push({ ...seg });
    }
  }

  // 剔除夹在同向墙面之间长度 < 2.0m 的微小退进/凸起短边，然后再做一次同向合并
  const cleanedSegs: Seg[] = [];
  for (let i = 0; i < merged.length; i++) {
    const cur = merged[i];
    const len = Math.hypot(cur.p1[0] - cur.p0[0], cur.p1[1] - cur.p0[1]);
    const prev = merged[(i - 1 + merged.length) % merged.length];
    const next = merged[(i + 1) % merged.length];
    if (
      len < 2.0 &&
      prev.type === next.type &&
      (prev.type === 'H' || prev.type === 'V') &&
      Math.abs(prev.coord - next.coord) < 2.2
    ) {
      continue;
    }
    const lastClean = cleanedSegs[cleanedSegs.length - 1];
    if (
      lastClean &&
      lastClean.type === cur.type &&
      (cur.type === 'H' || cur.type === 'V')
    ) {
      const l1 = Math.hypot(
        lastClean.p1[0] - lastClean.p0[0],
        lastClean.p1[1] - lastClean.p0[1]
      );
      const l2 = Math.hypot(cur.p1[0] - cur.p0[0], cur.p1[1] - cur.p0[1]);
      lastClean.coord =
        (lastClean.coord * l1 + cur.coord * l2) / Math.max(1e-6, l1 + l2);
      lastClean.p1 = cur.p1;
    } else {
      cleanedSegs.push({ ...cur });
    }
  }

  // 检查首尾同向合并
  if (
    cleanedSegs.length > 2 &&
    cleanedSegs[0].type === cleanedSegs[cleanedSegs.length - 1].type &&
    (cleanedSegs[0].type === 'H' || cleanedSegs[0].type === 'V')
  ) {
    const last = cleanedSegs.pop()!;
    const first = cleanedSegs[0];
    const l1 = Math.hypot(
      first.p1[0] - first.p0[0],
      first.p1[1] - first.p0[1]
    );
    const l2 = Math.hypot(last.p1[0] - last.p0[0], last.p1[1] - last.p0[1]);
    first.coord = (first.coord * l1 + last.coord * l2) / Math.max(1e-6, l1 + l2);
    first.p0 = last.p0;
  }

  if (cleanedSegs.length < 3) return ring;

  // 求相邻边的交点生成规整顶点
  const snappedRot: [number, number][] = [];
  for (let i = 0; i < cleanedSegs.length; i++) {
    const a = cleanedSegs[i];
    const b = cleanedSegs[(i + 1) % cleanedSegs.length];

    let vx: number;
    let vy: number;

    if (a.type === 'H' && b.type === 'V') {
      vx = b.coord;
      vy = a.coord;
    } else if (a.type === 'V' && b.type === 'H') {
      vx = a.coord;
      vy = b.coord;
    } else if (a.type === 'H') {
      vx = b.p0[0];
      vy = a.coord;
    } else if (a.type === 'V') {
      vx = a.coord;
      vy = b.p0[1];
    } else if (b.type === 'H') {
      vx = a.p1[0];
      vy = b.coord;
    } else if (b.type === 'V') {
      vx = b.coord;
      vy = a.p1[1];
    } else {
      vx = b.p0[0];
      vy = b.p0[1];
    }

    const prevV = snappedRot[snappedRot.length - 1];
    if (!prevV || Math.hypot(vx - prevV[0], vy - prevV[1]) > 0.5) {
      snappedRot.push([vx, vy]);
    }
  }

  if (snappedRot.length < 3) return ring;

  // 旋转回地理坐标系
  const cosBack = Math.cos(theta);
  const sinBack = Math.sin(theta);
  const outRing: Position[] = snappedRot.map(([u, v]) => {
    const x = u * cosBack - v * sinBack;
    const y = u * sinBack + v * cosBack;
    return proj.toLngLat([x, y]);
  });

  // 闭合环
  outRing.push([outRing[0][0], outRing[0][1]]);
  return outRing;
}

/**
 * 规整建筑多边形（外环直角化，过滤面积过小的屋顶碎孔）
 */
export function regularizeBuildingPolygon(
  poly: Feature<Polygon>,
  minHoleAreaM2 = 30
): Feature<Polygon> {
  const rings = poly.geometry.coordinates;
  if (!rings.length) return poly;

  const regOuter = regularizeBuildingRing(rings[0]);
  const cleanedRings: Position[][] = [regOuter];

  for (let i = 1; i < rings.length; i++) {
    try {
      const holePoly = turf.polygon([rings[i]]);
      if (turf.area(holePoly) >= minHoleAreaM2) {
        cleanedRings.push(regularizeBuildingRing(rings[i]));
      }
    } catch {
      // Skip degenerate hole
    }
  }

  return {
    type: 'Feature',
    geometry: {
      type: 'Polygon',
      coordinates: cleanedRings,
    },
    properties: poly.properties,
  };
}

export interface GeoBounds {
  west: number;
  south: number;
  east: number;
  north: number;
}

function isPointOnTileBorder(pt: Position, bounds?: GeoBounds): boolean {
  if (!bounds) return false;
  const eps = 0.000018; // ~1.8m 容差，覆盖 simplify 后的贴边顶点
  return (
    Math.abs(pt[0] - bounds.west) <= eps ||
    Math.abs(pt[0] - bounds.east) <= eps ||
    Math.abs(pt[1] - bounds.south) <= eps ||
    Math.abs(pt[1] - bounds.north) <= eps
  );
}

/**
 * 边界钉死版 Chaikin 切角平滑：
 * 仅平滑瓦片内部拐角，严禁将贴在瓦片边界上的顶点向内收缩，
 * 彻底消除跨瓦片河道、道路、草坪接缝处的“V 字收腰”和细缝。
 */
export function smoothRingChaikin(
  ring: Position[],
  iterations = 1,
  tileBounds?: GeoBounds
): Position[] {
  if (ring.length < 5) return ring;

  let pts: Position[] = ring.slice(0, -1);
  for (let iter = 0; iter < iterations; iter++) {
    const next: Position[] = [];
    const n = pts.length;
    for (let i = 0; i < n; i++) {
      const p0 = pts[i];
      const p1 = pts[(i + 1) % n];
      const on0 = isPointOnTileBorder(p0, tileBounds);
      const on1 = isPointOnTileBorder(p1, tileBounds);

      if (on0 && on1) {
        // 整条边贴在瓦片边界上：原样保留，绝不内缩
        next.push(p0);
      } else if (on0) {
        next.push(p0);
        next.push([0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]]);
      } else if (on1) {
        next.push([0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]]);
        next.push(p1);
      } else {
        next.push([0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]]);
        next.push([0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]]);
      }
    }
    pts = next;
  }

  pts.push([pts[0][0], pts[0][1]]);
  return pts;
}

export function smoothPolygon(
  poly: Feature<Polygon>,
  iterations = 1,
  minHoleAreaM2 = 25,
  tileBounds?: GeoBounds
): Feature<Polygon> {
  const rings = poly.geometry.coordinates;
  if (!rings.length) return poly;

  const outRings: Position[][] = [
    smoothRingChaikin(rings[0], iterations, tileBounds),
  ];
  for (let i = 1; i < rings.length; i++) {
    try {
      const holePoly = turf.polygon([rings[i]]);
      if (turf.area(holePoly) >= minHoleAreaM2) {
        outRings.push(smoothRingChaikin(rings[i], iterations, tileBounds));
      }
    } catch {
      // Ignore degenerate hole
    }
  }

  return {
    type: 'Feature',
    geometry: {
      type: 'Polygon',
      coordinates: outRings,
    },
    properties: poly.properties,
  };
}

function parseHexColor(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  if (clean.length !== 6) return [224, 220, 212];
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}

function toHexColor(r: number, g: number, b: number): string {
  const clamp = (v: number) =>
    Math.min(255, Math.max(0, Math.round(v)))
      .toString(16)
      .padStart(2, '0');
  return `#${clamp(r)}${clamp(g)}${clamp(b)}`;
}

function blendHexColors(
  c1: string,
  w1: number,
  c2: string,
  w2: number
): string {
  const [r1, g1, b1] = parseHexColor(c1);
  const [r2, g2, b2] = parseHexColor(c2);
  const total = Math.max(1, w1 + w2);
  return toHexColor(
    (r1 * w1 + r2 * w2) / total,
    (g1 * w1 + g2 * w2) / total,
    (b1 * w1 + b2 * w2) / total
  );
}

type BBox = [number, number, number, number];

function getPolyBBox(poly: Feature<Polygon>): BBox {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const [x, y] of poly.geometry.coordinates[0]) {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  return [minX, minY, maxX, maxY];
}

function bboxesTouch(a: BBox, b: BBox, pad: number): boolean {
  return !(
    a[2] + pad < b[0] ||
    b[2] + pad < a[0] ||
    a[3] + pad < b[1] ||
    b[3] + pad < a[1]
  );
}

/**
 * 跨瓦片边界无缝融合：
 * 仅对触碰瓦片边缘（touchesEdge === true）的跨边界多边形做空间邻接聚类与 turf.union 融合，
 * 瓦片内部多边形直接透传，保证零额外开销。
 */
export function mergeAcrossTileSeams<
  P extends { area: number; touchesEdge?: boolean; color?: string; height?: number },
>(
  features: Feature<Polygon, P>[],
  options: { regularizeMerged?: boolean; bufferKm?: number } = {}
): Feature<Polygon, P>[] {
  const interior: Feature<Polygon, P>[] = [];
  const edgeFeatures: Feature<Polygon, P>[] = [];

  for (const f of features) {
    if (f.properties?.touchesEdge) {
      edgeFeatures.push(f);
    } else {
      interior.push(f);
    }
  }

  if (edgeFeatures.length <= 1) {
    return features;
  }

  const n = edgeFeatures.length;
  const bboxes = edgeFeatures.map(getPolyBBox);
  const visited = new Uint8Array(n);
  const mergedOutput: Feature<Polygon, P>[] = [...interior];
  const bufferKm = options.bufferKm ?? 0.0007;
  const PAD = Math.max(0.000014, bufferKm * 0.018);

  for (let i = 0; i < n; i++) {
    if (visited[i]) continue;
    visited[i] = 1;

    // BFS 找出彼此紧邻的跨瓦片连通簇
    const cluster: number[] = [i];
    const queue: number[] = [i];
    while (queue.length > 0) {
      const cur = queue.shift()!;
      for (let j = 0; j < n; j++) {
        if (visited[j]) continue;
        if (bboxesTouch(bboxes[cur], bboxes[j], PAD)) {
          visited[j] = 1;
          cluster.push(j);
          queue.push(j);
        }
      }
    }

    if (cluster.length === 1) {
      mergedOutput.push(edgeFeatures[i]);
      continue;
    }

    // 使用微小正缓冲消除接缝浮点间隙后 union，再回缩
    let acc: Feature<Polygon | MultiPolygon> | null = null;
    let totalArea = 0;
    let blendedColor = edgeFeatures[cluster[0]].properties.color;
    let weightedHeightSum = 0;
    let hasHeight = typeof edgeFeatures[cluster[0]].properties.height === 'number';
    const baseProps = { ...edgeFeatures[cluster[0]].properties };

    for (const idx of cluster) {
      const feat = edgeFeatures[idx];
      const w = Math.max(1, feat.properties.area || 1);
      if (blendedColor && feat.properties.color) {
        blendedColor = blendHexColors(
          blendedColor,
          totalArea || w,
          feat.properties.color,
          w
        );
      }
      if (hasHeight && typeof feat.properties.height === 'number') {
        weightedHeightSum += feat.properties.height * w;
      } else {
        hasHeight = false;
      }
      totalArea += w;

      try {
        const buffered = turf.buffer(feat, bufferKm, { units: 'kilometers' }) as
          | Feature<Polygon | MultiPolygon>
          | undefined;
        const candidate = buffered ?? feat;
        if (!acc) {
          acc = candidate;
        } else {
          const u: Feature<Polygon | MultiPolygon> | null = turf.union(
            turf.featureCollection([acc, candidate])
          );
          if (u) acc = u;
        }
      } catch {
        // Fallback: keep original if union fails on self-intersection
      }
    }

    if (!acc) {
      for (const idx of cluster) mergedOutput.push(edgeFeatures[idx]);
      continue;
    }

    // 轻微回缩恢复原始边界宽度
    let finalGeom: Feature<Polygon | MultiPolygon> = acc;
    try {
      const shrunk = turf.buffer(acc, -(bufferKm * 0.85), {
        units: 'kilometers',
      }) as Feature<Polygon | MultiPolygon> | undefined;
      if (shrunk && shrunk.geometry) {
        finalGeom = shrunk;
      }
    } catch {
      // Keep acc if negative buffer collapses thin piece
    }

    const mergedHeight =
      hasHeight && totalArea > 0
        ? Math.round((weightedHeightSum / totalArea) * 10) / 10
        : undefined;

    const emitPoly = (coords: Position[][]) => {
      if (!coords.length || coords[0].length < 4) return;
      let poly: Feature<Polygon, P> = {
        type: 'Feature',
        geometry: { type: 'Polygon', coordinates: coords },
        properties: {
          ...baseProps,
          area: Math.round(totalArea),
          ...(blendedColor ? { color: blendedColor } : {}),
          ...(mergedHeight !== undefined ? { height: mergedHeight } : {}),
        },
      };
      if (options.regularizeMerged) {
        poly = regularizeBuildingPolygon(poly) as Feature<Polygon, P>;
      }
      mergedOutput.push(poly);
    };

    if (finalGeom.geometry.type === 'Polygon') {
      emitPoly(finalGeom.geometry.coordinates);
    } else if (finalGeom.geometry.type === 'MultiPolygon') {
      for (const polyCoords of finalGeom.geometry.coordinates) {
        emitPoly(polyCoords);
      }
    }
  }

  return mergedOutput;
}

interface RoadEndCap {
  polyIndex: number;
  tip: Position;
  dir: [number, number]; // unit outward direction in local meters
  halfWidthM: number;
}

/**
 * 提取每个细长道路多边形的主轴两端点及外延方向，用于预测被遮挡的道路连通走廊
 */
function extractRoadEndCaps<P extends { area: number }>(
  roads: Feature<Polygon, P>[]
): RoadEndCap[] {
  const caps: RoadEndCap[] = [];

  for (let i = 0; i < roads.length; i++) {
    const ring = roads[i].geometry.coordinates[0];
    if (!ring || ring.length < 5) continue;

    const proj = createLocalProjection(ring);
    const pts: [number, number][] = [];
    for (let k = 0; k < ring.length - 1; k++) {
      pts.push(proj.toXY(ring[k]));
    }

    // 2D PCA 求主轴方向
    let cxx = 0;
    let cxy = 0;
    let cyy = 0;
    for (const [x, y] of pts) {
      cxx += x * x;
      cxy += x * y;
      cyy += y * y;
    }
    const angle = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
    const ux = Math.cos(angle);
    const uy = Math.sin(angle);

    let minProj = Infinity;
    let maxProj = -Infinity;
    let minPerp = Infinity;
    let maxPerp = -Infinity;

    for (const [x, y] of pts) {
      const p = x * ux + y * uy;
      const q = -x * uy + y * ux;
      if (p < minProj) minProj = p;
      if (p > maxProj) maxProj = p;
      if (q < minPerp) minPerp = q;
      if (q > maxPerp) maxPerp = q;
    }

    const lengthM = maxProj - minProj;
    const widthM = maxPerp - minPerp;
    // 只对明显呈条带状的道路段提取端点（长宽比 >= 1.5 且长度 >= 10m）
    if (lengthM < 10 || lengthM / Math.max(1, widthM) < 1.5) continue;

    const halfWidthM = Math.min(9, Math.max(3.2, (roads[i].properties.area / lengthM) * 0.5));

    // 计算两个端点处的局部质心位置
    let sumMinX = 0;
    let sumMinY = 0;
    let cntMin = 0;
    let sumMaxX = 0;
    let sumMaxY = 0;
    let cntMax = 0;
    const tipBand = Math.min(6, lengthM * 0.18);

    for (const [x, y] of pts) {
      const p = x * ux + y * uy;
      if (p <= minProj + tipBand) {
        sumMinX += x;
        sumMinY += y;
        cntMin++;
      }
      if (p >= maxProj - tipBand) {
        sumMaxX += x;
        sumMaxY += y;
        cntMax++;
      }
    }

    if (cntMin > 0) {
      caps.push({
        polyIndex: i,
        tip: proj.toLngLat([sumMinX / cntMin, sumMinY / cntMin]),
        dir: [-ux, -uy],
        halfWidthM,
      });
    }
    if (cntMax > 0) {
      caps.push({
        polyIndex: i,
        tip: proj.toLngLat([sumMaxX / cntMax, sumMaxY / cntMax]),
        dir: [ux, uy],
        halfWidthM,
      });
    }
  }

  return caps;
}

/**
 * 道路断点连续性自动预测：
 * 检测间距在 3m~42m 内且方向基本对准（夹角 < 36°）的两个道路末端，
 * 自动生成平滑过渡连接走廊，修复跨瓦片或大树冠/天桥遮挡造成的道路断裂。
 */
export function predictRoadContinuity<P extends { area: number; tileKey: string }>(
  roads: Feature<Polygon, P>[]
): Feature<Polygon, P>[] {
  if (roads.length < 2) return roads;

  const caps = extractRoadEndCaps(roads);
  if (caps.length < 2) return roads;

  const bridges: Feature<Polygon, P>[] = [];
  const usedPairs = new Set<string>();
  const MAX_GAP_M = 42;
  const MIN_GAP_M = 2.5;
  const MIN_COS_ALIGN = 0.81; // ~36° 以内对准

  for (let i = 0; i < caps.length; i++) {
    const a = caps[i];
    let bestJ = -1;
    let bestDist = MAX_GAP_M;

    for (let j = i + 1; j < caps.length; j++) {
      const b = caps[j];
      if (a.polyIndex === b.polyIndex) continue;

      const pairKey =
        a.polyIndex < b.polyIndex
          ? `${a.polyIndex}-${b.polyIndex}`
          : `${b.polyIndex}-${a.polyIndex}`;
      if (usedPairs.has(pairKey)) continue;

      const mPerDegLat = 111320;
      const mPerDegLng =
        111320 * Math.cos((((a.tip[1] + b.tip[1]) * 0.5) * Math.PI) / 180);
      const dx = (b.tip[0] - a.tip[0]) * mPerDegLng;
      const dy = (b.tip[1] - a.tip[1]) * mPerDegLat;
      const dist = Math.hypot(dx, dy);

      if (dist < MIN_GAP_M || dist >= bestDist) continue;

      const vx = dx / dist;
      const vy = dy / dist;

      // 要求端点 A 朝向 B、端点 B 朝向 A（彼此相向延伸）
      const alignA = a.dir[0] * vx + a.dir[1] * vy;
      const alignB = -(b.dir[0] * vx + b.dir[1] * vy);
      if (alignA >= MIN_COS_ALIGN && alignB >= MIN_COS_ALIGN) {
        bestDist = dist;
        bestJ = j;
      }
    }

    if (bestJ !== -1) {
      const b = caps[bestJ];
      const pairKey =
        a.polyIndex < b.polyIndex
          ? `${a.polyIndex}-${b.polyIndex}`
          : `${b.polyIndex}-${a.polyIndex}`;
      usedPairs.add(pairKey);

      const bridgeHalfWidthKm = ((a.halfWidthM + b.halfWidthM) * 0.5) / 1000;
      try {
        const line = turf.lineString([a.tip, b.tip]);
        const corridor = turf.buffer(line, bridgeHalfWidthKm, {
          units: 'kilometers',
          steps: 4,
        }) as Feature<Polygon> | undefined;

        if (corridor && corridor.geometry.type === 'Polygon') {
          bridges.push({
            type: 'Feature',
            geometry: corridor.geometry,
            properties: {
              ...roads[a.polyIndex].properties,
              area: Math.round(bestDist * (a.halfWidthM + b.halfWidthM)),
            },
          });
        }
      } catch {
        // Ignore degenerate bridge
      }
    }
  }

  if (bridges.length === 0) {
    return roads;
  }

  // 将预测的桥梁走廊与相邻道路本体 union 融合，彻底消除路面内部描边横线
  const taggedBridges: Feature<Polygon, P>[] = bridges.map((b) => ({
    ...b,
    properties: { ...b.properties, touchesEdge: true },
  }));
  const taggedRoads: Feature<Polygon, P>[] = roads.map((r, idx) => ({
    ...r,
    properties: {
      ...r.properties,
      touchesEdge:
        (r.properties as { touchesEdge?: boolean }).touchesEdge ||
        caps.some((c) => c.polyIndex === idx),
    },
  }));

  return mergeAcrossTileSeams([...taggedRoads, ...taggedBridges], {
    bufferKm: 0.0008,
  });
}

