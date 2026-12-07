/**
 * Extracts video_id from a frame object or frame name string.
 * Supports formats like:
 * - K11_V012_0120_010605.webp -> K11_V012
 * - L01_V001_000125.webp -> L01_V001
 * - V001_000125.webp -> V001
 */
/**
 * Normalizes video ID formatting.
 * Specifically, N videos always use "-" instead of "_", e.g. N003-V003.
 * Other videos (like L01_V001, K01_V001) retain their original underscore format.
 */
export const normalizeVideoId = (id) => {
  if (!id) return '';
  const trimmed = String(id).trim().replace(/\.[^.]+$/, '');
  if (/^[Nn]\d+/i.test(trimmed)) {
    return trimmed.replace(/^([Nn]\d+)[_]([Vv]\d+)/i, '$1-$2');
  }
  return trimmed;
};

export const extractVideoId = (shotOrName) => {
  if (!shotOrName) return '';
  if (typeof shotOrName === 'object') {
    if (shotOrName.video_id) return normalizeVideoId(shotOrName.video_id);
    shotOrName = shotOrName.frame_name || shotOrName.filepath || '';
  }
  const frameName = String(shotOrName).split(/[\\/]/).pop().split('?')[0];
  const nameWithoutExtension = frameName.replace(/\.[^.]+$/, '');
  const parts = nameWithoutExtension.split('_');

  if (parts.length < 2) return normalizeVideoId(nameWithoutExtension);

  const lastPart = parts.at(-1);
  if (/^\d+$/.test(lastPart)) {
    const secondLastPart = parts.at(-2);
    if (parts.length >= 4 && /^\d+$/.test(secondLastPart)) {
      return normalizeVideoId(parts.slice(0, -2).join('_'));
    }
    return normalizeVideoId(parts.slice(0, -1).join('_'));
  }

  return normalizeVideoId(parts.join('_'));
};

/**
 * Returns the source-video frame encoded in a keyframe name or shot object.
 *
 * Search results can contain an index frame_id that differs from the rendered
 * keyframe. For DRES timestamps, the rendered keyframe name is authoritative:
 * K11_V012_0120_010605.webp represents source-video frame 10605.
 * L01_V001_000125.webp represents source-video frame 125.
 */
export const getDresFrameNumber = (shot = {}) => {
  const frameName = String(shot?.frame_name || shot?.filepath || '').split(/[\\/]/).pop().split('?')[0];
  const nameWithoutExtension = frameName.replace(/\.[^.]+$/, '');
  const parts = nameWithoutExtension.split('_');

  if (parts.length >= 2) {
    const lastPart = parts.at(-1);
    if (/^\d+$/.test(lastPart)) {
      return Number.parseInt(lastPart, 10);
    }
  }

  const indexedFrame = Number(shot?.frame_id);
  return Number.isFinite(indexedFrame) ? indexedFrame : 0;
};

