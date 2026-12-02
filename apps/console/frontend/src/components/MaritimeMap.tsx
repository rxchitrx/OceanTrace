import React, { useEffect, useRef } from 'react';
import L from 'leaflet';
import { AttributionResponse, LayerVisibility, VesselCandidate } from '../types';

interface MaritimeMapProps {
  data: AttributionResponse | null;
  selectedMmsi: number | null;
  onSelectMmsi: (mmsi: number) => void;
  layers: LayerVisibility;
  timeStep: number;
  recenterNonce: number;
  fullSceneZoomNonce: number;
}

export const MaritimeMap: React.FC<MaritimeMapProps> = ({
  data,
  selectedMmsi,
  onSelectMmsi,
  layers,
  timeStep,
  recenterNonce,
  fullSceneZoomNonce,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const fullSceneGroupRef = useRef<L.LayerGroup | null>(null);
  const sarGroupRef = useRef<L.LayerGroup | null>(null);
  const distractorsGroupRef = useRef<L.LayerGroup | null>(null);
  const focusGroupRef = useRef<L.LayerGroup | null>(null);
  const lastCaseNameRef = useRef<string | null>(null);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const map = L.map(containerRef.current, {
      center: [28.7, -89.2],
      zoom: 11,
      zoomControl: false,
      attributionControl: true,
    });

    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      maxZoom: 18,
    }).addTo(map);

    L.control.zoom({ position: 'topright' }).addTo(map);

    fullSceneGroupRef.current = L.layerGroup().addTo(map);
    sarGroupRef.current = L.layerGroup().addTo(map);
    distractorsGroupRef.current = L.layerGroup().addTo(map);
    focusGroupRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  // Auto-fit bounds to the incident patch + trajectory when switching cases or clicking Re-center
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !data) return;
    const caseChanged = lastCaseNameRef.current !== data.case.name;
    if (!caseChanged && recenterNonce === 0) return;
    lastCaseNameRef.current = data.case.name;

    const [minLat, minLon, maxLat, maxLon] = data.bbox;
    const bounds = L.latLngBounds([minLat, minLon], [maxLat, maxLon]);

    const focusVessel = data.vessels.find((v) => v.mmsi === selectedMmsi) || data.vessels[0];
    if (focusVessel) {
      for (const pt of [
        ...focusVessel.v4_track,
        ...focusVessel.gt_track,
        ...focusVessel.pre_track.slice(-5),
        ...focusVessel.post_track.slice(0, 5),
      ]) {
        bounds.extend(pt);
      }
    }
    map.fitBounds(bounds.pad(0.22), { animate: true, duration: 0.45 });
  }, [data?.case.name, recenterNonce]);

  // Zoom out to the entire ~70km satellite swath when requested
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !data?.full_scene || fullSceneZoomNonce === 0) return;
    const [sMinLat, sMinLon, sMaxLat, sMaxLon] = data.full_scene.scene_bbox;
    map.fitBounds(
      L.latLngBounds([sMinLat, sMinLon], [sMaxLat, sMaxLon]).pad(0.08),
      { animate: true, duration: 0.5 }
    );
  }, [fullSceneZoomNonce]);

  // Full ~70km satellite scene layer (underneath the zoomed patch)
  useEffect(() => {
    const group = fullSceneGroupRef.current;
    if (!group) return;
    group.clearLayers();
    if (!data?.full_scene || !layers.fullScene) return;

    const [sMinLat, sMinLon, sMaxLat, sMaxLon] = data.full_scene.scene_bbox;
    const sceneBounds: L.LatLngBoundsExpression = [
      [sMinLat, sMinLon],
      [sMaxLat, sMaxLon],
    ];

    L.imageOverlay(data.full_scene.scene_png_b64, sceneBounds, {
      opacity: 0.72,
      interactive: false,
    }).addTo(group);

    if (data.full_scene.footprint.length >= 4) {
      L.polygon(data.full_scene.footprint, {
        color: '#94a3b8',
        weight: 1,
        dashArray: '6 6',
        fill: false,
        opacity: 0.45,
        interactive: false,
      }).addTo(group);
    }
  }, [data?.full_scene, layers.fullScene]);

  // High-res 256x256 SAR patch & toggleable vivid orange oil-slick annotation
  useEffect(() => {
    const group = sarGroupRef.current;
    if (!group) return;
    group.clearLayers();
    if (!data) return;

    const [minLat, minLon, maxLat, maxLon] = data.bbox;
    const bounds: L.LatLngBoundsExpression = [
      [minLat, minLon],
      [maxLat, maxLon],
    ];

    if (layers.sarPatch) {
      L.imageOverlay(data.slick.raw_png_b64, bounds, {
        opacity: 0.9,
        interactive: false,
      }).addTo(group);
    }

    if (layers.slickMask) {
      L.imageOverlay(data.slick.mask_rgba_png_b64, bounds, {
        opacity: 0.92,
        interactive: false,
      }).addTo(group);
    }

    L.rectangle(bounds, {
      color: '#ff6b35',
      weight: 1.2,
      dashArray: '4 4',
      fill: false,
      opacity: layers.slickMask ? 0.85 : 0.4,
      interactive: false,
    }).addTo(group);
  }, [data, layers.sarPatch, layers.slickMask]);

  // Distractor vessel tracks
  useEffect(() => {
    const group = distractorsGroupRef.current;
    if (!group) return;
    group.clearLayers();
    if (!data || !layers.distractors) return;

    for (const v of data.vessels) {
      if (v.mmsi === selectedMmsi) continue;
      const line = L.polyline(v.v4_track, {
        color: '#64748b',
        weight: 1.3,
        opacity: 0.42,
      });
      line.bindTooltip(`#${v.rank} · MMSI ${v.mmsi} · d_M ${v.mahal_v4.toFixed(1)}`, {
        sticky: true,
        className: 'vessel-tooltip',
      });
      line.on('click', () => onSelectMmsi(v.mmsi));
      line.addTo(group);
    }
  }, [data, selectedMmsi, layers.distractors, onSelectMmsi]);

  // Focused vessel trajectory + uncertainty corridor
  useEffect(() => {
    const group = focusGroupRef.current;
    if (!group) return;
    group.clearLayers();
    if (!data) return;

    const vessel: VesselCandidate | undefined =
      data.vessels.find((v) => v.mmsi === selectedMmsi) || data.vessels[0];
    if (!vessel) return;

    const { t_pre, t_gap } = data.params;
    const gapEnd = t_pre + t_gap;

    // Pre-blackout observed AIS
    const preCount = Math.min(vessel.pre_track.length, timeStep + 1);
    if (preCount >= 2) {
      L.polyline(vessel.pre_track.slice(0, preCount), {
        color: '#38bdf8',
        weight: 2.8,
        opacity: 0.95,
      }).addTo(group);
    }

    // Blackout phase
    const gapVisible = Math.max(0, Math.min(t_gap, timeStep - t_pre + 1));
    if (gapVisible > 0) {
      const bridgeStart = vessel.pre_track[vessel.pre_track.length - 1];

      if (layers.corridor && vessel.ellipses_68.length > 0) {
        for (let i = 0; i < gapVisible; i += 2) {
          if (vessel.ellipses_95[i]) {
            L.polygon(vessel.ellipses_95[i], {
              color: '#10b981',
              weight: 0.6,
              opacity: 0.32,
              fillColor: '#10b981',
              fillOpacity: 0.08,
              interactive: false,
            }).addTo(group);
          }
          if (vessel.ellipses_68[i]) {
            L.polygon(vessel.ellipses_68[i], {
              color: '#10b981',
              weight: 0.9,
              opacity: 0.55,
              fillColor: '#10b981',
              fillOpacity: 0.16,
              interactive: false,
            }).addTo(group);
          }
        }
      }

      if (layers.hermite && vessel.hermite_track.length > 0) {
        L.polyline([bridgeStart, ...vessel.hermite_track.slice(0, gapVisible)], {
          color: '#a78bfa',
          weight: 2.0,
          dashArray: '4 5',
          opacity: 0.9,
        }).addTo(group);
      }

      if (layers.linear && vessel.linear_track.length > 0) {
        L.polyline([bridgeStart, ...vessel.linear_track.slice(0, gapVisible)], {
          color: '#94a3b8',
          weight: 1.8,
          dashArray: '2 5',
          opacity: 0.85,
        }).addTo(group);
      }

      if (layers.groundTruth && vessel.gt_track.length > 0) {
        L.polyline([bridgeStart, ...vessel.gt_track.slice(0, gapVisible)], {
          color: '#f59e0b',
          weight: 2.4,
          dashArray: '6 4',
          opacity: 0.95,
        }).addTo(group);
      }

      // Estimated Release / Closest Point of Approach (CPA) marker on the oil slick
      if (vessel.cpa_slick && vessel.cpa_vessel && timeStep >= vessel.cpa_t_min) {
        if (vessel.dist_km_v4 > 0.025) {
          L.polyline([vessel.cpa_vessel, vessel.cpa_slick], {
            color: '#f59e0b',
            weight: 1.5,
            dashArray: '3 4',
            opacity: 0.85,
            interactive: false,
          }).addTo(group);
        }

        const relLabel =
          vessel.cpa_rel_sar_min <= 0
            ? `${Math.abs(vessel.cpa_rel_sar_min).toFixed(0)}m before SAR`
            : `+${vessel.cpa_rel_sar_min.toFixed(0)}m after SAR`;

        L.circleMarker(vessel.cpa_slick, {
          radius: 7,
          color: '#f59e0b',
          weight: 2,
          fillColor: '#0b0f16',
          fillOpacity: 0.9,
        })
          .bindTooltip(
            `Est. Origin / CPA · t=${vessel.cpa_t_min}m (${relLabel}) · ${Math.round(vessel.dist_km_v4 * 1000)} m`,
            { className: 'vessel-tooltip', direction: 'right', offset: [8, 0] }
          )
          .addTo(group);
      }

      L.polyline([bridgeStart, ...vessel.v4_track.slice(0, gapVisible)], {
        color: '#10b981',
        weight: 3.2,
        opacity: 1,
      }).addTo(group);
    }

    // First Dot (AIS OFF / Blackout Start) at pre_track[-1]
    const aisOffPt = vessel.pre_track[vessel.pre_track.length - 1];
    if (aisOffPt && timeStep >= t_pre - 1) {
      L.circleMarker(aisOffPt, {
        radius: 10,
        color: '#ff6b35',
        weight: 1.4,
        fillColor: '#ff6b35',
        fillOpacity: 0.2,
        interactive: false,
      }).addTo(group);

      L.circleMarker(aisOffPt, {
        radius: 5.5,
        color: '#ffffff',
        weight: 2,
        fillColor: '#ff6b35',
        fillOpacity: 1,
      })
        .bindTooltip(`AIS OFF (Blackout Start) · MMSI ${vessel.mmsi} · t=${t_pre - 1}m`, {
          className: 'vessel-tooltip',
          direction: 'top',
          offset: [0, -8],
        })
        .addTo(group);
    }

    // Post-blackout observed AIS + extended follow-through past the second dot
    if (timeStep >= gapEnd && vessel.post_track.length > 0) {
      const postCount = Math.min(vessel.post_track.length, timeStep - gapEnd + 1);
      const lastGapPt = vessel.v4_track[vessel.v4_track.length - 1];
      const postPts: [number, number][] = [lastGapPt, ...vessel.post_track.slice(0, postCount)];
      if (timeStep >= 44 && vessel.post_follow_track && vessel.post_follow_track.length > 0) {
        postPts.push(...vessel.post_follow_track);
      }
      if (postPts.length >= 2) {
        L.polyline(postPts, {
          color: '#38bdf8',
          weight: 2.8,
          opacity: 0.95,
        }).addTo(group);
      }

      // Second Dot (AIS ON / Reacquired) at post_track[0]
      const aisOnPt = vessel.post_track[0];
      if (aisOnPt) {
        L.circleMarker(aisOnPt, {
          radius: 10,
          color: '#38bdf8',
          weight: 1.4,
          fillColor: '#38bdf8',
          fillOpacity: 0.2,
          interactive: false,
        }).addTo(group);

        L.circleMarker(aisOnPt, {
          radius: 5.5,
          color: '#ffffff',
          weight: 2,
          fillColor: '#38bdf8',
          fillOpacity: 1,
        })
          .bindTooltip(`AIS ON (Reacquired) · MMSI ${vessel.mmsi} · t=${gapEnd}m`, {
            className: 'vessel-tooltip',
            direction: 'top',
            offset: [0, -8],
          })
          .addTo(group);
      }
    }

    // Active moving vessel marker during timeline scrub (when not resting at t=44 full view)
    if (timeStep < 44) {
      let pos: [number, number] | null = null;
      let fill = '#38bdf8';
      if (timeStep < t_pre) {
        pos = vessel.pre_track[Math.min(timeStep, vessel.pre_track.length - 1)];
      } else if (timeStep < gapEnd) {
        pos = vessel.v4_track[Math.min(timeStep - t_pre, vessel.v4_track.length - 1)];
        fill = '#10b981';
      } else {
        pos = vessel.post_track[Math.min(timeStep - gapEnd, vessel.post_track.length - 1)];
      }

      if (pos) {
        L.circleMarker(pos, {
          radius: 5,
          color: '#0b0f16',
          weight: 2,
          fillColor: fill,
          fillOpacity: 1,
        })
          .bindTooltip(`MMSI ${vessel.mmsi} · t=${timeStep}m`, { className: 'vessel-tooltip' })
          .addTo(group);
      }
    }
  }, [data, selectedMmsi, layers, timeStep]);

  return <div ref={containerRef} className="leaflet-container" />;
};
