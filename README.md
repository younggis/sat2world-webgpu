# Sat2World 🌍✨

> 基于 MapLibre GL JS 与 WebGPU 的纯前端实时卫星图 AI 识别与 3D 场景生成引擎。  
> Real-time 3D world generation from satellite imagery directly in the browser.

## ✨ 核心特性 (Features)

- **零后端依赖**：全部 AI 推理与几何转换均在浏览器端完成（Web Worker + WebGPU / WASM）。
- **按级自动建模**：缩放地图至 `Zoom >= 15` 时，自动拦截当前视野内的卫星影像瓦片并进行实时语义分割。
- **贴地 3D 生成**：结合真实 3D 地形高程（DEM），自动将识别出的建筑拉伸为 3D 白模、水体渲染为动态水面、林地区域通过 GPU 实例化批量生成 3D 树林。

## 🛠️ 技术栈 (Tech Stack)

- **地图与地形**：MapLibre GL JS (v4+) + Esri World Imagery + AWS Terrarium DEM
- **前端 AI 推理**：ONNX Runtime Web (WebGPU 优先，自动降级 WASM) + 轻量遥感分割模型 (SegFormer-B0)
- **空间计算与 3D**：Turf.js + Three.js (`InstancedMesh`)
- **工程化**：Vite + TypeScript

## 🗺️ MVP 开发路线 (Roadmap)

- [x] Phase 0: 项目初始化与 Git 仓库搭建
- [ ] Phase 1: MapLibre 3D 地形、卫星底图与视野瓦片计算
- [ ] Phase 2: 遥感语义分割轻量模型导出 (ONNX)
- [ ] Phase 3: Web Worker + WebGPU 实时推理与 2D 掩码叠加验证
- [ ] Phase 4: 掩码矢量化 (GeoJSON) 与 3D 建筑贴地拉伸
- [ ] Phase 5: Three.js 实例化渲染 3D 树林与 LRU 缓存优化

## 🚀 快速开始 (Getting Started)

```bash
npm install
npm run dev
```
