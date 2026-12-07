// src/api.js

export const BASE_URL = import.meta.env.VITE_BACKEND_BASE_URL !== undefined 
  ? import.meta.env.VITE_BACKEND_BASE_URL 
  : (typeof window !== 'undefined' && (window.location.port === '2408' || window.location.port === '80' || window.location.port === '443' || !window.location.port) ? '' : `http://${typeof window !== 'undefined' ? window.location.hostname : 'localhost'}:2108`);
export const VIDEO_BACKEND_BASE_URL = import.meta.env.VITE_VIDEO_BACKEND_BASE_URL || BASE_URL;
export const DRES_BASE_URL = (import.meta.env.VITE_DRES_BASE_URL || 'https://eventretrieval.one').replace(/\/$/, '');

export function getWsUrl() {
  // Derive ws(s):// from the REST base; fall back to same-origin if BASE_URL is relative.
  if (/^https?:/i.test(BASE_URL)) {
    return `${BASE_URL.replace(/^http/i, 'ws').replace(/\/$/, '')}/ws`;
  }
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${window.location.host}${BASE_URL.replace(/\/$/, '')}/ws`;
}

async function handleResponse(response) {
  if (!response.ok) {
    let errorMessage = `HTTP Error: ${response.status}`;
    try {
      const errorData = await response.json();
      errorMessage = errorData.detail || errorMessage;
    } catch {
      // Bỏ qua nếu response không phải là JSON
    }
    throw new Error(errorMessage);
  }
  return response.json();
}

/**
 * Tìm kiếm đơn tầng (Single Stage Search)
 */
export async function searchSingle(searchData, imageFile = null) {
  const formData = new FormData();
  formData.append('search_data', JSON.stringify(searchData));

  if (imageFile) {
    formData.append('query_image', imageFile, imageFile.name);
  }

  const response = await fetch(`${BASE_URL}/search`, {
    method: 'POST',
    body: formData,
  });
  return handleResponse(response);
}

/**
 * Tìm kiếm đa tầng (Temporal Search)
 */
export async function searchTemporal(temporalPayload) {
  const response = await fetch(`${BASE_URL}/temporal_search`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(temporalPayload),
  });
  return handleResponse(response);
}

/**
 * Tìm kiếm Semantic ASR
 */
export async function searchSemanticAsr(payload) {
  const response = await fetch(`${BASE_URL}/search_semantic_asr`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return handleResponse(response);
}

/**
 * Tải ảnh cục bộ tạm thời lên server
 */
export async function uploadImage(file) {
  const formData = new FormData();
  formData.append('image', file);

  const response = await fetch(`${BASE_URL}/upload_image`, {
    method: 'POST',
    body: formData,
  });
  return handleResponse(response);
}

/**
 * Tìm kiếm hình ảnh bằng từ khóa qua Google
 */
export async function googleImageSearch(query) {
  const response = await fetch(`${BASE_URL}/google_images?q=${encodeURIComponent(query)}`);
  const urls = await handleResponse(response);
  return { image_urls: urls };
}

export async function enhanceQuery(payload) {
  const response = await fetch(`${BASE_URL}/enhance_query`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    cache: 'no-store',
    body: JSON.stringify(payload),
  });
  return handleResponse(response);
}

/**
 * Lấy thông tin video (đặc biệt là FPS)
 */
export async function getVideoInfo(videoId) {
  const response = await fetch(`${BASE_URL.replace(/\/$/, '')}/video_info/${encodeURIComponent(videoId)}`);
  return handleResponse(response);
}

// In-memory cache for resolved timestamps to ensure instantaneous response
const timestampCache = new Map();

/**
 * Lấy timestamp chính xác (ms) cho frame của video (đặc biệt là video N)
 */
export async function getVideoTimestamp(videoId, frameId) {
  const cacheKey = `${videoId}_${frameId}`;
  if (timestampCache.has(cacheKey)) {
    return timestampCache.get(cacheKey);
  }
  const response = await fetch(
    `${BASE_URL.replace(/\/$/, '')}/video_timestamp/${encodeURIComponent(videoId)}/${encodeURIComponent(frameId)}`
  );
  const data = await handleResponse(response);
  if (data && typeof data.timestamp_ms === 'number') {
    timestampCache.set(cacheKey, data);
  }
  return data;
}

/**
 * Batch lấy timestamps (ms) cho danh sách frames
 */
export async function getVideoTimestamps(videoId, frameIds) {
  const response = await fetch(`${BASE_URL.replace(/\/$/, '')}/video_timestamps`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video_id: videoId, frame_ids: frameIds }),
  });
  const data = await handleResponse(response);
  if (data && data.timestamps) {
    for (const [fid, ts] of Object.entries(data.timestamps)) {
      timestampCache.set(`${videoId}_${fid}`, {
        video_id: videoId,
        frame_id: Number(fid),
        timestamp_ms: ts,
        is_n_video: data.is_n_video,
        mapped: data.mapped,
      });
    }
  }
  return data;
}

/**
 * Resolve submission timestamp in milliseconds:
 * - If video starts with 'N', searches the N-video timestamp JSON mapping.
 * - Otherwise calculates Math.floor(frameId / fps * 1000).
 */
export async function resolveSubmissionTimestamp(videoId, frameId) {
  if (!videoId) return 0;
  const isNVideo = String(videoId).trim().toUpperCase().startsWith('N');
  if (isNVideo) {
    try {
      const data = await getVideoTimestamp(videoId, frameId);
      if (data?.is_n_video && data.mapped === true && typeof data.timestamp_ms === 'number') {
        return Math.round(data.timestamp_ms);
      }
    } catch (err) {
      throw new Error(`Cannot submit N video ${videoId}: timestamp mapping lookup failed (${err.message})`);
    }
    throw new Error(`Cannot submit N video ${videoId}: no timestamp mapping is available for frame ${frameId}`);
  }

  // Fallback to standard fps calculation
  try {
    const info = await getVideoInfo(videoId);
    const fps = info?.fps || 25;
    return Math.floor((frameId / fps) * 1000);
  } catch (err) {
    console.warn(`Failed to get video info for ${videoId}:`, err);
    return Math.floor((frameId / 25) * 1000);
  }
}

let cachedStructureMode = typeof window !== 'undefined' ? localStorage.getItem('opencubee2_video_structure_mode') : null;

export function getLanConfig() {
  const storedIp = typeof window !== 'undefined' ? localStorage.getItem('opencubee2_lan_video_ip') : null;
  const storedPort = typeof window !== 'undefined' ? localStorage.getItem('opencubee2_lan_video_port') : null;
  const storedDir = typeof window !== 'undefined' ? localStorage.getItem('opencubee2_lan_video_dir') : null;

  const envIp = (import.meta.env.VITE_LAN_VIDEO_IP || import.meta.env.LAN_VIDEO_IP || '').trim();
  const envPort = (import.meta.env.VITE_LAN_VIDEO_PORT || import.meta.env.LAN_VIDEO_PORT || '').trim();
  const envDir = (import.meta.env.VITE_LAN_VIDEO_DIR || import.meta.env.LAN_VIDEO_DIR || '').trim();

  return {
    ip: (storedIp !== null && storedIp !== '') ? storedIp : envIp,
    port: (storedPort !== null && storedPort !== '') ? storedPort : (envPort || '8000'),
    dir: (storedDir !== null && storedDir !== '') ? storedDir : envDir,
    isCustom: storedIp !== null && storedIp !== '',
  };
}

export function setLanConfig({ ip, port, dir }) {
  if (typeof window !== 'undefined') {
    if (ip !== undefined) localStorage.setItem('opencubee2_lan_video_ip', (ip || '').trim());
    if (port !== undefined) localStorage.setItem('opencubee2_lan_video_port', (port || '').trim());
    if (dir !== undefined) localStorage.setItem('opencubee2_lan_video_dir', (dir || '').trim());
  }
}

export function getLanVideoBaseUrl() {
  const { ip, port, dir } = getLanConfig();
  if (!ip || !port) return null;
  const cleanDir = dir.replace(/^\/+|\/+$/g, '');
  return `http://${ip}:${port}${cleanDir ? `/${cleanDir}` : ''}`;
}

export async function testLanVideoConnection(ip, port) {
  const targetIp = (ip || '').trim();
  const targetPort = (port || '8000').trim();
  if (!targetIp) return { ok: false, error: 'IP is required' };
  const url = `http://${targetIp}:${targetPort}/`;
  try {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 2500);
    const resp = await fetch(url, { method: 'HEAD', signal: controller.signal });
    clearTimeout(timeoutId);
    return { ok: true, status: resp.status };
  } catch (err) {
    return { ok: false, error: err.message };
  }
}

export function setVideoStructureMode(mode) {
  cachedStructureMode = mode;
  if (typeof window !== 'undefined') {
    try {
      localStorage.setItem('opencubee2_video_structure_mode', mode);
    } catch (_) {}
  }
}

export function getVideoCandidates(videoId) {
  const vidId = videoId.endsWith('.mp4') ? videoId : `${videoId}.mp4`;
  const lanBase = getLanVideoBaseUrl();
  const serverUrl = `${VIDEO_BACKEND_BASE_URL.replace(/\/$/, '')}/videos/${encodeURIComponent(vidId)}`;

  if (!lanBase) {
    return [{ url: serverUrl, mode: 'server' }];
  }

  const prefix = vidId.split('_')[0];
  const nestedUrl = prefix && prefix !== vidId 
    ? `${lanBase}/${prefix}/${encodeURIComponent(vidId)}`
    : null;
  const flatUrl = `${lanBase}/${encodeURIComponent(vidId)}`;

  // If the directory structure was already identified, immediately use that structure
  if (cachedStructureMode === 'nested' && nestedUrl) {
    return [
      { url: nestedUrl, mode: 'nested' },
      { url: serverUrl, mode: 'server' }
    ];
  }
  if (cachedStructureMode === 'flat') {
    return [
      { url: flatUrl, mode: 'flat' },
      { url: serverUrl, mode: 'server' }
    ];
  }

  // First time initialization: provide candidates in priority order
  const candidates = [];
  if (nestedUrl) candidates.push({ url: nestedUrl, mode: 'nested' });
  candidates.push({ url: flatUrl, mode: 'flat' });
  candidates.push({ url: serverUrl, mode: 'server' });
  return candidates;
}

export function getVideoUrl(videoId) {
  const candidates = getVideoCandidates(videoId);
  return candidates[0].url;
}



export function getVideoSubtitleUrl(videoId) {
  return `${BASE_URL.replace(/\/$/, '')}/video_subtitles/${encodeURIComponent(videoId)}.vtt`;
}


export function getVideoThumbnailUrl(videoId, frame, width = 160) {
  const params = new URLSearchParams({
    frame: String(Math.max(0, Math.round(frame))),
    width: String(width),
  });
  return `${BASE_URL.replace(/\/$/, '')}/video_thumbnail/${encodeURIComponent(videoId)}?${params.toString()}`;
}

/**
 * Fetch similar frames for a given frame name using the backend's /similar endpoint
 */
export async function getSimilarFrames(frameName, limit = 15, threshold = 0.95, scope = {}) {
  const url = new URL(`${BASE_URL}/similar`);
  url.searchParams.append('frame_name', frameName);
  url.searchParams.append('limit', limit);
  url.searchParams.append('threshold', threshold);
  url.searchParams.append('search_scope', JSON.stringify(scope));

  const response = await fetch(url.toString(), {
    method: 'GET',
    headers: { 'Accept': 'application/json' },
  });
  return handleResponse(response);
}

/** Read-only preview of the frames that a Drop would hide. */
export async function previewDropSimilarFrames(sourceFrameName, threshold = 0.90, models = ['beit3']) {
  const response = await fetch(`${BASE_URL}/dropped_frames/similar/preview`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ source_frame_name: sourceFrameName, threshold, models }),
  });
  return handleResponse(response);
}

/** Confirm a preview and hide those frames for every user of this deployment. */
export async function dropSimilarFrames(sourceFrameName, frameNames, droppedBy, threshold = 0.95, models = ['beit3']) {
  const response = await fetch(`${BASE_URL}/dropped_frames/similar`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      source_frame_name: sourceFrameName,
      frame_names: frameNames,
      dropped_by: droppedBy || null,
      threshold,
      models,
    }),
  });
  return handleResponse(response);
}

export async function runMultiAgentSearch(payload) {
  const response = await fetch(`${BASE_URL}/chatbot/search`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return handleResponse(response);
}

export async function getFrameInfo(frameName) {
  const response = await fetch(`${BASE_URL}/media/frame_info?frame_name=${encodeURIComponent(frameName)}`);
  return handleResponse(response);
}

export async function getAudioList() {
  const response = await fetch(`${BASE_URL}/audio/list`);
  return handleResponse(response);
}

export async function uploadAudioFiles(files) {
  const formData = new FormData();
  for (const file of files) {
    formData.append('files', file);
  }
  const response = await fetch(`${BASE_URL}/audio/upload`, {
    method: 'POST',
    body: formData,
  });
  return handleResponse(response);
}

export function getAudioFileUrl(filename) {
  return `${BASE_URL.replace(/\/$/, '')}/audio/file/${encodeURIComponent(filename)}`;
}
