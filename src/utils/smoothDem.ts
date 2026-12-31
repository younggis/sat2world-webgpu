import maplibregl from 'maplibre-gl';

const TERRARIUM_BASE =
  'https://s3.amazonaws.com/elevation-tiles-prod/terrarium';

// 内存缓存已平滑的高程瓦片 PNG，避免重复拉取与计算
const demTileCache = new Map<string, ArrayBuffer>();
const MAX_DEM_CACHE = 160;

/**
 * 可分离盒式平滑（2 轮 ≈ 高斯平滑），用于消除城区 DEM 中的建筑回波与坑洼噪点
 */
function boxBlurSeparable(
  src: Float32Array,
  width: number,
  height: number,
  radius: number
): Float32Array {
  const tmp = new Float32Array(src.length);
  const dst = new Float32Array(src.length);

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const row = y * width;
    let sum = 0;
    let count = 0;
    for (let x = 0; x <= radius && x < width; x++) {
      sum += src[row + x];
      count++;
    }
    for (let x = 0; x < width; x++) {
      tmp[row + x] = sum / count;
      const removeX = x - radius;
      if (removeX >= 0) {
        sum -= src[row + removeX];
        count--;
      }
      const addX = x + radius + 1;
      if (addX < width) {
        sum += src[row + addX];
        count++;
      }
    }
  }

  // Vertical pass
  for (let x = 0; x < width; x++) {
    let sum = 0;
    let count = 0;
    for (let y = 0; y <= radius && y < height; y++) {
      sum += tmp[y * width + x];
      count++;
    }
    for (let y = 0; y < height; y++) {
      dst[y * width + x] = sum / count;
      const removeY = y - radius;
      if (removeY >= 0) {
        sum -= tmp[removeY * width + x];
        count--;
      }
      const addY = y + radius + 1;
      if (addY < height) {
        sum += tmp[addY * width + x];
        count++;
      }
    }
  }

  return dst;
}

/**
 * 注册 `smooth-dem://{z}/{x}/{y}` 自定义高程瓦片协议：
 * - 低海拔平坦城区（< 55m）强平滑去除建筑回波造成的坑洼；
 * - 真实山地（> 55m）平滑过渡并保留真实山体起伏；
 * - 瓦片边界 4px 渐进融合回原始高程，确保相邻高程瓦片零接缝。
 */
export function registerSmoothDemProtocol(): void {
  maplibregl.addProtocol('smooth-dem', async (params, abortController) => {
    const path = params.url.replace('smooth-dem://', '');
    const cached = demTileCache.get(path);
    if (cached) {
      return { data: cached.slice(0) };
    }

    const remoteUrl = `${TERRARIUM_BASE}/${path}.png`;
    const response = await fetch(remoteUrl, {
      mode: 'cors',
      signal: abortController.signal,
    });
    if (!response.ok) {
      throw new Error(`DEM fetch failed (${response.status}): ${remoteUrl}`);
    }

    const blob = await response.blob();
    const bitmap = await createImageBitmap(blob);
    const width = bitmap.width;
    const height = bitmap.height;

    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      bitmap.close();
      return { data: await blob.arrayBuffer() };
    }

    ctx.drawImage(bitmap, 0, 0);
    bitmap.close();

    const imgData = ctx.getImageData(0, 0, width, height);
    const data = imgData.data;
    const total = width * height;
    const rawElev = new Float32Array(total);

    // 1. 解码 Terrarium RGB -> 真实海拔（米）
    for (let i = 0; i < total; i++) {
      const idx = i * 4;
      rawElev[i] =
        data[idx] * 256 + data[idx + 1] + data[idx + 2] / 256 - 32768;
    }

    // 2. 两轮大半径盒式滤波（近似高斯），彻底抹平城区坑洼
    const pass1 = boxBlurSeparable(rawElev, width, height, 6);
    const smoothElev = boxBlurSeparable(pass1, width, height, 6);

    // 3. 自适应融合：低海拔城区 100% 采用平滑地面，高海拔山地保留真实起伏，边缘 5px 过渡防接缝
    const EDGE_BLEND_PX = 5;
    for (let y = 0; y < height; y++) {
      const dyEdge = Math.min(y, height - 1 - y);
      const row = y * width;

      for (let x = 0; x < width; x++) {
        const dxEdge = Math.min(x, width - 1 - x);
        const edgeDist = Math.min(dxEdge, dyEdge);
        const edgeFactor =
          edgeDist >= EDGE_BLEND_PX ? 1 : edgeDist / EDGE_BLEND_PX;

        const i = row + x;
        const orig = rawElev[i];
        const smoothed = smoothElev[i];

        // 0~45m 城区全平滑；45~110m 山麓平滑过渡；>110m 山体保留 75% 原始细节
        let urbanWeight = 1.0;
        if (smoothed > 110) {
          urbanWeight = 0.25;
        } else if (smoothed > 45) {
          urbanWeight = 1.0 - ((smoothed - 45) / 65) * 0.75;
        }

        const w = urbanWeight * edgeFactor;
        const finalElev = orig * (1 - w) + smoothed * w;

        // 4. 重新编码回 Terrarium RGB
        const v = Math.max(0, Math.min(65535.996, finalElev + 32768));
        const r = Math.floor(v / 256);
        const g = Math.floor(v - r * 256);
        const b = Math.floor((v - r * 256 - g) * 256);

        const idx = i * 4;
        data[idx] = r;
        data[idx + 1] = g;
        data[idx + 2] = b;
        data[idx + 3] = 255;
      }
    }

    ctx.putImageData(imgData, 0, 0);
    const outBlob = await canvas.convertToBlob({ type: 'image/png' });
    const outBuf = await outBlob.arrayBuffer();

    if (demTileCache.size >= MAX_DEM_CACHE) {
      const oldest = demTileCache.keys().next().value;
      if (oldest) demTileCache.delete(oldest);
    }
    demTileCache.set(path, outBuf);

    return { data: outBuf.slice(0) };
  });
}
