import maplibregl from 'maplibre-gl';
import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { TreePoint } from '../workers/aiWorker';

const MAX_TREE_INSTANCES = 30_000;

function colorizeGeometry(
  geometry: THREE.BufferGeometry,
  hexColor: number
): THREE.BufferGeometry {
  const nonIndexed = geometry.index ? geometry.toNonIndexed() : geometry;
  const posAttr = nonIndexed.getAttribute('position');
  const colors = new Float32Array(posAttr.count * 3);
  const color = new THREE.Color(hexColor);

  for (let i = 0; i < posAttr.count; i++) {
    colors[i * 3] = color.r;
    colors[i * 3 + 1] = color.g;
    colors[i * 3 + 2] = color.b;
  }

  nonIndexed.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  nonIndexed.deleteAttribute('uv');
  return nonIndexed;
}

/**
 * 使用基础几何体拼装低多边形（Low-Poly）树木：
 * 棕色圆柱树干 + 三层深浅绿圆锥树冠，旋转至 +Z 朝上（底座在 z=0）
 */
function createLowPolyTreeGeometry(): THREE.BufferGeometry {
  const trunk = new THREE.CylinderGeometry(0.6, 0.95, 4.2, 6);
  trunk.translate(0, 2.1, 0);

  const lowerCanopy = new THREE.ConeGeometry(5.2, 7.5, 7);
  lowerCanopy.translate(0, 6.6, 0);

  const midCanopy = new THREE.ConeGeometry(4.1, 6.2, 7);
  midCanopy.translate(0, 10.2, 0);

  const upperCanopy = new THREE.ConeGeometry(2.8, 4.8, 7);
  upperCanopy.translate(0, 13.4, 0);

  const parts = [
    colorizeGeometry(trunk, 0x5c3a21),
    colorizeGeometry(lowerCanopy, 0x1b5e20),
    colorizeGeometry(midCanopy, 0x2e7d32),
    colorizeGeometry(upperCanopy, 0x43a047),
  ];

  const merged = mergeGeometries(parts, false);
  for (const part of parts) {
    part.dispose();
  }
  if (!merged) {
    throw new Error('Failed to merge Low-Poly tree geometries');
  }

  merged.rotateX(Math.PI / 2);
  merged.computeVertexNormals();
  return merged;
}

export class ThreeTreeLayer implements maplibregl.CustomLayerInterface {
  readonly id = 'ai-trees-layer';
  readonly type = 'custom' as const;
  readonly renderingMode = '3d' as const;

  private map: maplibregl.Map | null = null;
  private renderer: THREE.WebGLRenderer | null = null;
  private scene = new THREE.Scene();
  private camera = new THREE.Camera();
  private instancedMesh: THREE.InstancedMesh | null = null;

  private originMercator: maplibregl.MercatorCoordinate;
  // 按瓦片缓存预计算好的 Float32Array 实例矩阵（每棵树 16 个 float），避免重复查询地形海拔
  private matricesByTile = new Map<string, Float32Array>();
  private pendingPointsByTile = new Map<string, TreePoint[]>();
  private totalTreeCount = 0;
  private visible = true;

  private readonly dummyPos = new THREE.Vector3();
  private readonly dummyQuat = new THREE.Quaternion();
  private readonly dummyScale = new THREE.Vector3();
  private readonly dummyMatrix = new THREE.Matrix4();
  private readonly zAxis = new THREE.Vector3(0, 0, 1);
  private readonly originTranslation = new THREE.Matrix4();
  private readonly mvpMatrix = new THREE.Matrix4();

  constructor(originLngLat: [number, number]) {
    this.originMercator = maplibregl.MercatorCoordinate.fromLngLat(
      originLngLat,
      0
    );
    this.originTranslation.makeTranslation(
      this.originMercator.x,
      this.originMercator.y,
      this.originMercator.z
    );
  }

  onAdd(
    map: maplibregl.Map,
    gl: WebGLRenderingContext | WebGL2RenderingContext
  ): void {
    this.map = map;

    const ambientLight = new THREE.AmbientLight(0xffffff, 0.72);
    this.scene.add(ambientLight);

    const sunLight = new THREE.DirectionalLight(0xfffbeb, 0.85);
    sunLight.position.set(120, -100, 220).normalize();
    this.scene.add(sunLight);

    const fillLight = new THREE.DirectionalLight(0xcbd5e1, 0.35);
    fillLight.position.set(-100, 120, 80).normalize();
    this.scene.add(fillLight);

    const treeGeometry = createLowPolyTreeGeometry();
    const treeMaterial = new THREE.MeshLambertMaterial({
      vertexColors: true,
    });

    this.instancedMesh = new THREE.InstancedMesh(
      treeGeometry,
      treeMaterial,
      MAX_TREE_INSTANCES
    );
    this.instancedMesh.count = 0;
    this.instancedMesh.frustumCulled = false;
    this.scene.add(this.instancedMesh);

    this.renderer = new THREE.WebGLRenderer({
      canvas: map.getCanvas(),
      context: gl,
      antialias: true,
    });
    this.renderer.autoClear = false;

    for (const [key, pts] of this.pendingPointsByTile.entries()) {
      this.matricesByTile.set(key, this.computeTileMatrices(pts));
    }
    this.pendingPointsByTile.clear();
    this.flushInstanceBuffer();
  }

  onRemove(): void {
    if (this.instancedMesh) {
      this.instancedMesh.geometry.dispose();
      (this.instancedMesh.material as THREE.Material).dispose();
      this.scene.remove(this.instancedMesh);
      this.instancedMesh = null;
    }
    this.renderer?.dispose();
    this.renderer = null;
    this.map = null;
  }

  setVisible(visible: boolean): void {
    if (this.visible === visible) return;
    this.visible = visible;
    this.map?.triggerRepaint();
  }

  getTreeCount(): number {
    return this.totalTreeCount;
  }

  private computeTileMatrices(points: TreePoint[]): Float32Array {
    if (!this.map || points.length === 0) {
      return new Float32Array(0);
    }

    const ox = this.originMercator.x;
    const oy = this.originMercator.y;
    const oz = this.originMercator.z;
    const buf = new Float32Array(points.length * 16);

    for (let i = 0; i < points.length; i++) {
      const [lng, lat] = points[i];
      const elevation = this.map.queryTerrainElevation([lng, lat]) ?? 0;
      const mc = maplibregl.MercatorCoordinate.fromLngLat([lng, lat], elevation);
      const scale = 0.75 + Math.random() * 0.6;
      const rotationZ = Math.random() * Math.PI * 2;
      const unitScale = mc.meterInMercatorCoordinateUnits() * scale;

      this.dummyPos.set(mc.x - ox, mc.y - oy, mc.z - oz);
      this.dummyQuat.setFromAxisAngle(this.zAxis, rotationZ);
      this.dummyScale.set(unitScale, unitScale, unitScale);
      this.dummyMatrix.compose(this.dummyPos, this.dummyQuat, this.dummyScale);
      buf.set(this.dummyMatrix.elements, i * 16);
    }

    return buf;
  }

  setTileTrees(tileKey: string, points: TreePoint[]): void {
    if (!this.map || !this.instancedMesh) {
      this.pendingPointsByTile.set(tileKey, points);
      return;
    }

    // 每张瓦片只计算一次地形海拔和实例矩阵
    this.matricesByTile.set(tileKey, this.computeTileMatrices(points));
    this.flushInstanceBuffer();
  }

  removeTileTrees(tileKey: string): void {
    this.pendingPointsByTile.delete(tileKey);
    if (this.matricesByTile.delete(tileKey)) {
      this.flushInstanceBuffer();
    }
  }

  /**
   * 纯 Float32Array 内存拷贝更新 InstancedMesh（< 0.3ms），零海拔重算开销
   */
  private flushInstanceBuffer(): void {
    if (!this.instancedMesh || !this.map) return;

    const target = this.instancedMesh.instanceMatrix.array as Float32Array;
    let instanceOffset = 0;

    for (const chunk of this.matricesByTile.values()) {
      const chunkCount = chunk.length / 16;
      if (chunkCount === 0) continue;

      const remaining = MAX_TREE_INSTANCES - instanceOffset;
      if (remaining <= 0) break;

      const copyCount = Math.min(chunkCount, remaining);
      if (copyCount === chunkCount) {
        target.set(chunk, instanceOffset * 16);
      } else {
        target.set(chunk.subarray(0, copyCount * 16), instanceOffset * 16);
      }
      instanceOffset += copyCount;
    }

    this.totalTreeCount = instanceOffset;
    this.instancedMesh.count = instanceOffset;
    this.instancedMesh.instanceMatrix.needsUpdate = true;
    this.map.triggerRepaint();
  }

  render(
    _gl: WebGLRenderingContext | WebGL2RenderingContext,
    args: Parameters<maplibregl.CustomRenderMethod>[1]
  ): void {
    if (
      !this.visible ||
      !this.renderer ||
      !this.instancedMesh ||
      this.totalTreeCount === 0
    ) {
      return;
    }

    const rawMatrix =
      typeof args === 'object' &&
      args !== null &&
      'modelViewProjectionMatrix' in args
        ? (args as unknown as maplibregl.CustomRenderMethodInput)
            .modelViewProjectionMatrix
        : args;

    this.mvpMatrix.fromArray(rawMatrix as ArrayLike<number>);
    this.camera.projectionMatrix
      .copy(this.mvpMatrix)
      .multiply(this.originTranslation);

    this.renderer.resetState();
    this.renderer.render(this.scene, this.camera);
  }
}
