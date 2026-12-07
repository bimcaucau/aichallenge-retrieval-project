import { useEffect, useState } from 'react';
import { getImageUrl } from '../../utils/imageUrl';

const PAGE_SIZE = 50;
const MODEL_LABELS = {
  beit3: 'BEiT3',
  bge: 'BGE-VL',
  fgclip2: 'FG-CLIP 2',
  siglip2_naflex: 'SigLIP2 NAFlex',
};

export default function DropFramesPreviewModal({ preview, confirming, onCancel, onConfirm }) {
  const [page, setPage] = useState(0);
  const matches = preview.matches || [];
  const pageCount = Math.max(1, Math.ceil(matches.length / PAGE_SIZE));
  const visibleMatches = matches.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
  const modelLabels = (preview.models || ['beit3']).map((model) => MODEL_LABELS[model] || model);

  useEffect(() => {
    const onKeyDown = (event) => {
      if (event.key === 'Escape' && !confirming) onCancel();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [confirming, onCancel]);

  return (
    <div
      data-shortcut-scope="modal"
      className="fixed inset-0 z-[3000] flex items-center justify-center bg-black/75 p-3 backdrop-blur-sm"
      role="presentation"
      onMouseDown={(event) => { if (event.target === event.currentTarget && !confirming) onCancel(); }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="drop-preview-title"
        className="flex max-h-[90vh] w-full max-w-5xl flex-col overflow-hidden rounded-xl border border-[var(--border-color)] bg-[var(--bg-primary)] text-[var(--text-primary)] shadow-2xl"
      >
        <div className="flex items-start justify-between gap-4 border-b border-[var(--border-color)] p-4">
          <div>
            <h2 id="drop-preview-title" className="text-lg font-bold">Preview Drop: {matches.length} frames</h2>
            <p className="mt-1 text-sm text-[var(--text-secondary)]">
              {modelLabels.join(' + ')} similarity &gt; {preview.threshold}. These frames will disappear from shared search results only after you press OK.
            </p>
          </div>
          <button type="button" onClick={onCancel} disabled={confirming} aria-label="Close preview" className="rounded px-2 py-1 text-xl hover:bg-white/10 disabled:opacity-50">×</button>
        </div>

        <div className="min-h-0 flex-1 overflow-auto">
          <table className="w-full table-fixed text-left text-sm">
            <thead className="sticky top-0 z-10 bg-[var(--bg-secondary)] text-[var(--text-secondary)]">
              <tr>
                <th scope="col" className="w-32 px-3 py-2">Image</th>
                <th scope="col" className="px-3 py-2">Frame</th>
                <th scope="col" className="w-36 px-3 py-2">Matched model</th>
                <th scope="col" className="w-28 px-3 py-2 text-right">Similarity</th>
              </tr>
            </thead>
            <tbody>
              {visibleMatches.map((match) => (
                <tr key={match.frame_name} className="border-t border-[var(--border-color)]">
                  <td className="px-3 py-2">
                    <img src={getImageUrl(match.frame_name)} alt={match.frame_name} loading="lazy" className="h-16 w-28 rounded object-contain bg-black/20" />
                  </td>
                  <td className="break-all px-3 py-2 font-mono text-xs">
                    {match.frame_name}
                    {match.frame_name === preview.source_frame_name && <span className="ml-2 rounded bg-amber-500/20 px-1.5 py-0.5 font-sans text-amber-500">Selected</span>}
                  </td>
                  <td className="px-3 py-2 text-xs text-[var(--text-secondary)]">
                    {(match.models || preview.models || ['beit3']).map((model) => MODEL_LABELS[model] || model).join(', ')}
                  </td>
                  <td className="px-3 py-2 text-right font-mono">{Number(match.score).toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--border-color)] p-4">
          <div className="flex items-center gap-2 text-sm">
            <button type="button" onClick={() => setPage((current) => Math.max(0, current - 1))} disabled={page === 0 || confirming} className="rounded border border-[var(--border-color)] px-2 py-1 disabled:opacity-40">Previous</button>
            <span>{page + 1} / {pageCount}</span>
            <button type="button" onClick={() => setPage((current) => Math.min(pageCount - 1, current + 1))} disabled={page + 1 >= pageCount || confirming} className="rounded border border-[var(--border-color)] px-2 py-1 disabled:opacity-40">Next</button>
          </div>
          <div className="flex gap-2">
            <button type="button" onClick={onCancel} disabled={confirming} className="rounded-lg border border-[var(--border-color)] px-4 py-2 font-semibold disabled:opacity-50">Cancel</button>
            <button type="button" onClick={onConfirm} disabled={confirming || matches.length === 0} className="rounded-lg bg-red-600 px-4 py-2 font-semibold text-white hover:bg-red-700 disabled:opacity-50">
              {confirming ? 'Dropping…' : `OK · Drop ${matches.length} frames`}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
