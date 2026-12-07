// src/components/modals/FrameZoomModal.jsx
import React, { useState, useEffect } from 'react';
import toast from 'react-hot-toast';
import { getFrameInfo } from '../../api';

export default function FrameZoomModal({
  zoomedImage,
  onClose,
}) {
  const [frameInfo, setFrameInfo] = useState(null);
  const [loading, setLoading] = useState(false);
  const [copiedField, setCopiedField] = useState(null);

  // Extract URL and frameName
  const imageUrl = typeof zoomedImage === 'string' ? zoomedImage : (zoomedImage?.url || '');
  let rawFrameName = typeof zoomedImage === 'object' && zoomedImage?.frameName
    ? zoomedImage.frameName
    : '';

  if (!rawFrameName && imageUrl) {
    let clean = imageUrl;
    if (clean.includes('proxy_image?url=')) {
      try {
        const p = new URL(clean).searchParams.get('url');
        if (p) clean = p;
      } catch {}
    }
    clean = clean.split('?')[0].split('#')[0].split(/[\\/]/).pop() || '';
    rawFrameName = decodeURIComponent(clean);
  }

  const frameName = rawFrameName ? rawFrameName.replace(/\.[^/.]+$/, '') : '';
  const cleanDisplayName = (frameInfo?.frame_name || frameName || 'Unknown').replace(/\.[^/.]+$/, '');

  useEffect(() => {
    if (!frameName) {
      setFrameInfo(null);
      return;
    }

    let isMounted = true;
    setLoading(true);
    setFrameInfo(null);

    getFrameInfo(frameName)
      .then((data) => {
        if (isMounted) {
          setFrameInfo(data);
          setLoading(false);
        }
      })
      .catch((err) => {
        console.warn('Failed to fetch frame info for', frameName, err);
        if (isMounted) {
          setFrameInfo({
            frame_name: frameName,
            ocr_text: '',
            asr_text: '',
          });
          setLoading(false);
        }
      });

    return () => {
      isMounted = false;
    };
  }, [frameName]);

  // Handle ESC key
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onClose]);

  const copyToClipboard = (text, fieldName) => {
    if (!text) return;
    navigator.clipboard.writeText(text).then(() => {
      setCopiedField(fieldName);
      toast.success(`Copied ${fieldName}!`, { id: `copy-${fieldName}` });
      setTimeout(() => setCopiedField(null), 1800);
    });
  };

  if (!imageUrl) return null;

  return (
    <div
      data-shortcut-scope="modal"
      className="fixed inset-0 bg-black/90 z-[2500] flex flex-col items-center justify-center p-3 sm:p-5 backdrop-blur-md transition-opacity duration-200"
      onClick={onClose}
    >
      {/* Top action bar */}
      <div className="w-full max-w-5xl flex items-center justify-between px-2 mb-2">
        <div className="flex items-center gap-2 text-white/80 text-xs sm:text-sm font-mono">
          <i className="fas fa-magnifying-glass-plus text-amber-400"></i>
          <span className="font-bold text-white select-text">
            {cleanDisplayName || 'Frame Detail'}
          </span>
          {frameInfo?.video_id && (
            <span className="hidden sm:inline text-white/50 text-xs">
              ({frameInfo.video_id} • Shot {frameInfo.shot_id} • Frame {frameInfo.frame_id})
            </span>
          )}
        </div>

        <button
          onClick={onClose}
          className="text-white/70 hover:text-white hover:bg-white/15 rounded-full w-9 h-9 flex items-center justify-center transition-colors text-xl font-bold cursor-pointer"
          title="Close (ESC)"
        >
          &times;
        </button>
      </div>

      {/* Image Container */}
      <div
        className="relative flex items-center justify-center max-h-[64vh] max-w-full"
        onClick={(e) => e.stopPropagation()}
      >
        <img
          src={imageUrl}
          alt={cleanDisplayName || 'Zoomed Result'}
          className="max-h-[64vh] max-w-[92vw] object-contain rounded-xl shadow-2xl border border-white/10"
        />
      </div>

      {/* Metadata Panel (Name, OCR, ASR) */}
      <div
        className="w-full max-w-5xl bg-neutral-900/85 border border-white/15 rounded-xl p-3 sm:p-4 mt-3 shadow-2xl backdrop-blur-xl text-left select-text"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-2 border-b border-white/10">
          <div className="flex items-center gap-3">
            <span className="text-xs font-semibold text-white/50 uppercase tracking-wider">Frame ID:</span>
            <span className="font-mono text-sm sm:text-base font-bold text-amber-400 select-all">
              {cleanDisplayName}
            </span>
            <button
              onClick={() => copyToClipboard(cleanDisplayName, 'frame name')}
              className="px-2 py-0.5 rounded bg-white/10 hover:bg-white/20 text-white/80 hover:text-white text-[11px] font-medium transition-colors flex items-center gap-1 cursor-pointer"
              title="Copy frame name"
            >
              <i className={copiedField === 'frame name' ? 'fas fa-check text-emerald-400' : 'fas fa-copy'}></i>
              <span>{copiedField === 'frame name' ? 'Copied' : 'Copy'}</span>
            </button>
          </div>

          {loading && (
            <div className="flex items-center gap-1.5 text-xs text-amber-400">
              <i className="fas fa-circle-notch fa-spin"></i>
              <span>Fetching OCR & ASR...</span>
            </div>
          )}
        </div>

        {/* OCR & ASR side by side */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 mt-2.5">
          {/* OCR Box */}
          <div className="bg-black/40 border border-white/10 rounded-lg p-2.5 flex flex-col">
            <div className="flex items-center justify-between mb-1">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-sky-400 flex items-center gap-1.5">
                <i className="fas fa-font"></i>
                <span>OCR Text</span>
              </div>
              {frameInfo?.ocr_text && (
                <button
                  onClick={() => copyToClipboard(frameInfo.ocr_text, 'OCR')}
                  className="text-white/40 hover:text-white text-[10px] flex items-center gap-1 transition-colors cursor-pointer"
                  title="Copy OCR text"
                >
                  <i className={copiedField === 'OCR' ? 'fas fa-check text-emerald-400' : 'fas fa-copy'}></i>
                  <span>{copiedField === 'OCR' ? 'Copied' : 'Copy'}</span>
                </button>
              )}
            </div>
            <div className="text-xs text-gray-200 leading-relaxed break-words max-h-24 overflow-y-auto pr-1">
              {loading ? (
                <span className="text-white/30 italic">Loading OCR text...</span>
              ) : frameInfo?.ocr_text ? (
                <span className="select-text">{frameInfo.ocr_text}</span>
              ) : (
                <span className="text-white/30 italic">No OCR text detected</span>
              )}
            </div>
          </div>

          {/* ASR Box */}
          <div className="bg-black/40 border border-white/10 rounded-lg p-2.5 flex flex-col">
            <div className="flex items-center justify-between mb-1">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-emerald-400 flex items-center gap-1.5">
                <i className="fas fa-microphone"></i>
                <span>ASR Text</span>
              </div>
              {frameInfo?.asr_text && (
                <button
                  onClick={() => copyToClipboard(frameInfo.asr_text, 'ASR')}
                  className="text-white/40 hover:text-white text-[10px] flex items-center gap-1 transition-colors cursor-pointer"
                  title="Copy ASR text"
                >
                  <i className={copiedField === 'ASR' ? 'fas fa-check text-emerald-400' : 'fas fa-copy'}></i>
                  <span>{copiedField === 'ASR' ? 'Copied' : 'Copy'}</span>
                </button>
              )}
            </div>
            <div className="text-xs text-gray-200 leading-relaxed break-words max-h-24 overflow-y-auto pr-1">
              {loading ? (
                <span className="text-white/30 italic">Loading ASR text...</span>
              ) : frameInfo?.asr_text ? (
                <span className="select-text">{frameInfo.asr_text}</span>
              ) : (
                <span className="text-white/30 italic">No ASR text detected</span>
              )}
            </div>
          </div>
        </div>

        <div className="text-[10px] text-white/30 text-center mt-2">
          Press <kbd className="px-1 py-0.5 rounded bg-white/10 font-mono">ESC</kbd> or click outside to close
        </div>
      </div>
    </div>
  );
}

