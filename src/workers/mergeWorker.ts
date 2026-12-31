import {
  mergeAcrossTileSeams,
  predictRoadContinuity,
} from '../utils/geometry';
import type {
  BuildingFeature,
  GrassFeature,
  RailwayFeature,
  RoadFeature,
  WaterFeature,
} from './aiWorker';

export interface MergeWorkerRequest {
  version: number;
  buildings: BuildingFeature[];
  majorRoads: RoadFeature[];
  minorRoads: RoadFeature[];
  railways: RailwayFeature[];
  water: WaterFeature[];
  grass: GrassFeature[];
}

export interface MergeWorkerResponse {
  version: number;
  buildings: BuildingFeature[];
  majorRoads: RoadFeature[];
  minorRoads: RoadFeature[];
  railways: RailwayFeature[];
  water: WaterFeature[];
  grass: GrassFeature[];
}

self.addEventListener('message', (event: MessageEvent<MergeWorkerRequest>) => {
  const { version, buildings, majorRoads, minorRoads, railways, water, grass } =
    event.data;

  const mergedBuildings = mergeAcrossTileSeams(buildings, {
    regularizeMerged: true,
    bufferKm: 0.0011,
  });
  const mergedMajorRoads = predictRoadContinuity(
    mergeAcrossTileSeams(majorRoads, { bufferKm: 0.0022 })
  );
  const mergedMinorRoads = predictRoadContinuity(
    mergeAcrossTileSeams(minorRoads, { bufferKm: 0.0018 })
  );
  const mergedRailways = mergeAcrossTileSeams(railways, { bufferKm: 0.0018 });
  const mergedWater = mergeAcrossTileSeams(water, { bufferKm: 0.0022 });
  const mergedGrass = mergeAcrossTileSeams(grass, { bufferKm: 0.0015 });

  const response: MergeWorkerResponse = {
    version,
    buildings: mergedBuildings,
    majorRoads: mergedMajorRoads,
    minorRoads: mergedMinorRoads,
    railways: mergedRailways,
    water: mergedWater,
    grass: mergedGrass,
  };
  self.postMessage(response);
});
