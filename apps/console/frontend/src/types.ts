export interface CaseSummary {
  name: string;
  patch_id: string;
  target_mmsi: number;
  title: string;
  short_title: string;
  subtitle: string;
  sensor: string;
}

export interface FullSceneOverlay {
  scene_id: string;
  scene_bbox: [number, number, number, number];
  footprint: [number, number][];
  scene_png_b64: string;
}

export interface VesselCandidate {
  rank: number;
  rank_hermite: number;
  rank_linear: number;
  mmsi: number;
  is_target: boolean;
  mahal_v4: number;
  dist_km_v4: number;
  dist_km_hermite: number;
  dist_km_linear: number;
  turn_deg: number;
  ade_m_v4: number;
  ade_m_hermite: number;
  ade_m_linear: number;
  max_err_m_v4: number;
  max_err_m_hermite: number;
  max_err_m_linear: number;
  attribution_prob: number;
  cpa_vessel: [number, number];
  cpa_slick: [number, number];
  cpa_t_min: number;
  cpa_rel_sar_min: number;
  pre_track: [number, number][];
  post_track: [number, number][];
  post_follow_track: [number, number][];
  gt_track: [number, number][];
  v4_track: [number, number][];
  hermite_track: [number, number][];
  linear_track: [number, number][];
  ellipses_68: [number, number][][];
  ellipses_95: [number, number][][];
}

export interface AttributionResponse {
  case: {
    name: string;
    patch_id: string;
    title: string;
    short_title: string;
    subtitle: string;
    sensor: string;
    split: string;
    scene: string;
    acq_utc: string;
    geoloc_method: string;
    device: string;
  };
  bbox: [number, number, number, number];
  full_scene: FullSceneOverlay | null;
  center: [number, number];
  params: {
    t_pre: number;
    t_gap: number;
    t_post: number;
    total_steps: number;
    mask_thresh: number;
  };
  slick: {
    area_pct: number;
    pixel_count: number;
    centroid: [number, number];
    bearing_deg: number;
    raw_png_b64: string;
    heatmap_png_b64: string;
    mask_rgba_png_b64: string;
    overlay_png_b64: string;
  };
  summary: {
    num_candidates: number;
    target_mmsi: number;
    target_rank_v4: number;
    target_rank_hermite: number;
    target_rank_linear: number;
    target_mahal_v4: number;
    target_dist_m_v4: number;
    target_turn_deg: number;
    target_ade_m_v4: number;
    target_ade_m_hermite: number;
    target_ade_m_linear: number;
    target_attribution_prob: number;
    unattributed_prob: number;
  };
  vessels: VesselCandidate[];
}

export type SarViewMode = 'raw' | 'heatmap' | 'overlay';
export type InspectorTab = 'attribution' | 'sar' | 'benchmarks';

export interface LayerVisibility {
  fullScene: boolean;
  sarPatch: boolean;
  slickMask: boolean;
  corridor: boolean;
  groundTruth: boolean;
  hermite: boolean;
  linear: boolean;
  distractors: boolean;
}
