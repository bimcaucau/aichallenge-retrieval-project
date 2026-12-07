// src/components/AgentBottomPanel.jsx
import React, { useState } from 'react';
import { getImageUrl } from '../utils/imageUrl';

export default function AgentBottomPanel({
  isOpen,
  onClose,
  onOpen,
  agentFrames = [],
  agentLoading = false,
  currentQuery = '',
  searchModel = null,
  translationMode = 'off',
  onClearFrames,
  onZoom,
  onPreview,
  onContext,
  onQuickSearch,
  onToggleLock,
  lockedVideoIds = [],
  onPushToTeam,
  onPushToTrake,
  onSubmitDres,
}) {
  const [expandedFrame, setExpandedFrame] = useState(null);

  if (!isOpen) {
    if (agentFrames.length === 0 && !agentLoading) return null;
    return (
      <div className="absolute bottom-3 right-6 z-[100] flex items-center gap-2">
        <button
          type="button"
          onClick={onOpen}
          className="flex items-center gap-2 rounded-full border border-purple-500/50 bg-[#0b1020] px-3.5 py-1.5 text-xs font-semibold text-purple-300 shadow-2xl transition-all hover:border-purple-400 hover:bg-purple-950/80 hover:text-white"
          title="Open Agent Panel (Alt + L)"
        >
          <span className="flex h-4 w-4 items-center justify-center rounded-full bg-purple-500/20 text-[10px]">
            <i className={`fas ${agentLoading ? 'fa-spinner fa-spin' : 'fa-robot'}`} />
          </span>
          <span>Agent</span>
          <span className="rounded-full bg-purple-500/30 px-1.5 py-0.2 text-[10px] font-bold text-purple-200">
            {agentFrames.length}
          </span>
          <span className="text-[10px] text-slate-400 font-mono">Alt+L</span>
        </button>
      </div>
    );
  }

  const handleFrameClick = (event, frame) => {
    if (event.ctrlKey || event.metaKey) {
      event.preventDefault();
      if (event.altKey) onContext?.({ ...frame, contextView: 'video-timeline' });
      else if (event.shiftKey) onQuickSearch?.(frame);
      else onContext?.({ ...frame, contextView: 'neighbors' });
      return;
    }
    if (event.altKey) {
      event.preventDefault();
      onToggleLock?.(frame);
      return;
    }
    onZoom?.(getImageUrl(frame.url || frame.frame_name || frame.filepath));
  };

  const handleDragStart = (event, frame) => {
    const url = getImageUrl(frame.url || frame.frame_name || frame.filepath);
    event.dataTransfer.setData('application/json', JSON.stringify({ ...frame, url }));
    event.dataTransfer.setData('text/uri-list', url);
    event.dataTransfer.setData('text/plain', frame.frame_name || url);
    event.dataTransfer.effectAllowed = 'copy';
  };

  return (
    <div className="absolute bottom-0 left-0 right-0 z-[100] flex flex-col border-t border-[var(--border-color,#1e293b)] bg-[#070b19] text-slate-100 shadow-2xl">
      {/* Panel Header */}
      <div className="flex h-9 shrink-0 items-center justify-between border-b border-slate-800/80 px-4">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="flex items-center gap-1.5 font-bold text-xs text-purple-300">
            <span className="flex h-5 w-5 items-center justify-center rounded bg-purple-500/20 border border-purple-500/40 text-purple-400">
              <i className={`fas ${agentLoading ? 'fa-spinner fa-spin' : 'fa-robot'} text-[11px]`} />
            </span>
            <span>Agent Panel</span>
          </div>

          <span className="rounded-full border border-purple-500/30 bg-purple-950/60 px-2 py-0.5 text-[10px] font-bold text-purple-200">
            {agentFrames.length} frames
          </span>

          {searchModel && (
            <span className="hidden sm:inline-flex items-center gap-1 rounded bg-slate-800/80 px-1.5 py-0.5 text-[9px] font-mono text-slate-300 border border-slate-700/60" title="Active Search Model">
              <i className="fas fa-cubes text-[8px] text-purple-400" />
              {Array.isArray(searchModel) ? searchModel.join('+') : searchModel}
            </span>
          )}

          {translationMode && translationMode !== 'off' && (
            <span className="hidden sm:inline-flex items-center gap-1 rounded bg-indigo-950/70 px-1.5 py-0.5 text-[9px] font-mono text-indigo-300 border border-indigo-700/50" title="Active Translation Mode">
              <i className={translationMode === 'gg' ? 'fab fa-google text-[8px]' : 'fas fa-language text-[8px]'} />
              {translationMode === 'gg' ? 'ggTrans' : 'Auto Translate'}
            </span>
          )}

          {currentQuery && (
            <span className="hidden md:inline-block max-w-[280px] truncate text-[11px] text-slate-400 italic">
              "{currentQuery}"
            </span>
          )}

          {agentLoading && (
            <span className="flex items-center gap-1.5 text-[10px] text-amber-400 font-medium">
              <i className="fas fa-circle-notch fa-spin text-[10px]" /> Pipeline running...
            </span>
          )}
        </div>

        {/* Actions */}
        <div className="flex items-center gap-2">
          {agentFrames.length > 0 && (
            <button
              type="button"
              onClick={onClearFrames}
              className="rounded px-2 py-0.5 text-[10px] font-medium text-slate-400 hover:bg-slate-800 hover:text-red-300 transition-colors"
              title="Clear all agent frames"
            >
              <i className="fas fa-trash-can mr-1" /> Clear
            </button>
          )}

          <button
            type="button"
            onClick={onClose}
            className="flex items-center gap-1 rounded bg-slate-800/80 hover:bg-slate-700 px-2 py-0.5 text-[10px] font-medium text-slate-300 hover:text-white transition-colors"
            title="Close panel (Alt + L)"
          >
            <span>Minimize</span>
            <span className="text-[9px] font-mono opacity-60">(Alt+L)</span>
            <i className="fas fa-chevron-down text-[10px] ml-0.5" />
          </button>
        </div>
      </div>

      {/* Frame Strip */}
      <div className="custom-scrollbar flex h-[142px] items-center gap-2.5 overflow-x-auto px-4 py-2">
        {agentLoading && agentFrames.length === 0 ? (
          <div className="flex w-full items-center justify-center gap-3 text-xs text-slate-400">
            <i className="fas fa-circle-notch fa-spin text-purple-400 text-base" />
            <span>Multi-Agent pipeline executing: Checklist → Search → Select → Verify...</span>
          </div>
        ) : agentFrames.length === 0 ? (
          <div className="flex w-full items-center justify-center text-xs text-slate-500 italic">
            <i className="fas fa-robot mr-2 text-slate-600" />
            No agent frames yet. Click the <strong>"Agent"</strong> button next to Search to retrieve and verify frames.
          </div>
        ) : (
          agentFrames.map((frame, idx) => {
            const frameUrl = getImageUrl(frame.url || frame.frame_name || frame.filepath);
            const score = frame.total_score ?? frame.selection_score ?? frame.critic_score ?? frame.score ?? null;
            const isPassed = frame.is_passed !== false;
            const videoId = frame.video_id || (frame.frame_name ? frame.frame_name.split('_')[0] : '');
            const isLocked = lockedVideoIds.includes(videoId);
            const isExpanded = expandedFrame === (frame.frame_name || idx);

            return (
              <div
                key={`agent-frame-${frame.frame_name || frame.filepath || idx}`}
                draggable
                onDragStart={(e) => handleDragStart(e, frame)}
                onClick={(e) => handleFrameClick(e, frame)}
                className={`group relative flex h-[126px] w-[156px] shrink-0 flex-col overflow-hidden rounded-lg border bg-slate-900 shadow-md transition-all cursor-pointer select-none hover:-translate-y-0.5 hover:shadow-lg ${
                  isLocked ? 'border-amber-500/80 ring-1 ring-amber-500/50' : 'border-slate-800 hover:border-purple-500/60'
                }`}
                title="Click: Zoom | Ctrl+Click: Neighbors | Ctrl+Alt+Click: Timeline | Alt+Click: Lock"
              >
                {/* Thumbnail */}
                <div className="relative h-[82px] w-full overflow-hidden bg-slate-950">
                  <img
                    src={frameUrl}
                    alt={frame.frame_name || ''}
                    loading="lazy"
                    className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-105"
                  />

                  {/* Rank Badge */}
                  <div className="absolute top-1 left-1 rounded bg-black/70 px-1 py-0.2 text-[9px] font-bold text-amber-300">
                    #{idx + 1}
                  </div>

                  {/* Score Badge */}
                  {score !== null && (
                    <div
                      className={`absolute top-1 right-1 rounded px-1 py-0.2 text-[9px] font-bold ${
                        isPassed ? 'bg-emerald-950/80 text-emerald-300 border border-emerald-600/40' : 'bg-red-950/80 text-red-300 border border-red-600/40'
                      }`}
                    >
                      {Math.round(score)}%
                    </div>
                  )}

                  {/* Hover Quick Actions */}
                  <div className="absolute inset-0 flex items-center justify-center gap-1 bg-black/60 opacity-0 transition-opacity duration-150 group-hover:opacity-100">
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onZoom?.(frameUrl);
                      }}
                      className="rounded bg-slate-800/90 p-1 text-[10px] text-slate-200 hover:bg-purple-600 hover:text-white"
                      title="Zoom"
                    >
                      <i className="fas fa-search-plus" />
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onContext?.({ ...frame, contextView: 'neighbors' });
                      }}
                      className="rounded bg-slate-800/90 p-1 text-[10px] text-slate-200 hover:bg-purple-600 hover:text-white"
                      title="Neighbors"
                    >
                      <i className="fas fa-film" />
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onPushToTrake?.(frame);
                      }}
                      className="rounded bg-slate-800/90 p-1 text-[10px] text-slate-200 hover:bg-purple-600 hover:text-white"
                      title="Push to TraKe"
                    >
                      <i className="fas fa-plus" />
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onSubmitDres?.(frame);
                      }}
                      className="rounded bg-slate-800/90 p-1 text-[10px] text-amber-300 hover:bg-amber-600 hover:text-white"
                      title="Submit DRES"
                    >
                      <i className="fas fa-paper-plane" />
                    </button>
                  </div>
                </div>

                {/* Footer Info */}
                <div className="flex flex-1 flex-col justify-between p-1 text-[10px]">
                  <div className="truncate font-mono text-[9px] text-slate-300" title={frame.frame_name || ''}>
                    {frame.frame_name || frame.filepath || '?'}
                  </div>
                  <div className="flex items-center justify-between text-[9px] text-slate-400">
                    <span className="truncate">{videoId}</span>
                    {frame.artifacts?.asr_sentence_level && (
                      <span className="text-sky-400" title="Has sentence-level ASR">
                        <i className="fas fa-microphone text-[8px]" />
                      </span>
                    )}
                    {frame.artifacts?.ocr_text && (
                      <span className="text-amber-400" title="Has OCR">
                        <i className="fas fa-font text-[8px]" />
                      </span>
                    )}
                  </div>
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}

