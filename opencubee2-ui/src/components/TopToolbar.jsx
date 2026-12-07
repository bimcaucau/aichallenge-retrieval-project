// src/components/TopToolbar.jsx
import React, { useState, useRef, useEffect } from 'react';
import toast from 'react-hot-toast';
import { SEARCH_MODEL_OPTIONS, DEFAULT_SEARCH_MODEL } from '../App';

const THEME_ORDER = ['normal', 'dark', 'light', 'blue', 'neon', 'random', 'jujutsu'];
const THEME_META = {
  normal: { icon: 'fas fa-circle', label: 'Normal' },
  dark: { icon: 'fas fa-moon', label: 'Dark' },
  light: { icon: 'fas fa-wand-magic-sparkles', label: 'Purple' },
  blue: { icon: 'fas fa-snowflake', label: 'Blue' },
  neon: { icon: 'fas fa-circle-half-stroke', label: 'Static' },
  random: { icon: 'fas fa-shuffle', label: 'Random' },
  jujutsu: { icon: 'fas fa-ghost', label: 'Jujutsu Kaisen' },
};

const PARTITIONS_OPTIONS = [
  { label: 'Xe đạp (L23)', value: 'L23', icon: 'fas fa-bicycle' },
  { label: 'Múa lân (L22, L24)', value: 'L22,L24', icon: 'fas fa-dragon' },
  { label: 'Dạy học (L25)', value: 'L25', icon: 'fas fa-chalkboard-user' },
  { label: 'Nấu ăn (L26, L27, L30)', value: 'L26,L27,L30', icon: 'fas fa-utensils' },
];

const toolBtnBaseClasses = () =>
  'shrink-0 whitespace-nowrap inline-flex items-center justify-center gap-1 px-2 rounded-xl border text-[11px] font-medium transition-all duration-150 ease-out cursor-pointer select-none disabled:opacity-35 disabled:cursor-not-allowed';

const toolBtnStateClasses = (active) =>
  active
    ? 'shadow-sm font-medium'
    : 'bg-transparent border-[var(--border-color)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-hover)] hover:bg-[var(--glass-bg)]';

const ToolBtn = ({ onClick, icon, label, active = false, title = '', disabled = false, theme = '', responsive = true }) => {
  const isJJK = theme === 'jujutsu';

  const baseClasses = toolBtnBaseClasses();
  const stateClasses = toolBtnStateClasses(active);

  return (
    <button
      onClick={onClick}
      title={title || label}
      disabled={disabled}
      data-active={active ? 'true' : 'false'}
      data-topbar-button="true"
      className={`${baseClasses} ${stateClasses}`}
    >
      <i className={`${icon} ${isJJK ? 'text-[12px]' : 'text-[11px]'}`}></i>
      <span className={responsive ? 'hidden sm:inline' : 'inline'}>{label}</span>
    </button>
  );
};

function TopToolbar({
  username,
  userColor,
  theme,
  setTheme,
  dresMode,
  setDresMode,
  dresSessionId,
  onLogoutDres,
  onOpenDresLogin,
  showTrake,
  setShowTrake,
  isClustered,
  setIsClustered,
  isAmbiguous,
  setIsAmbiguous,
  dropSimilarMode = false,
  setDropSimilarMode = () => {},
  onOpenModal,
  showTimeRanges,
  onToggleTimeRanges,
  timeRangeDraft,
  onTimeRangeChange,
  timeRangeError,
  timeRangeActive,
  onReset,
  onToggleMobileMenu,
  timingInfo = null,
  searchModel,
  setSearchModel,
  translationMode = 'off',
  setTranslationMode = () => { },
  advancedAsrMode = 'off',
  onToggleAdvancedAsr = () => { },
  selectedPartitions = [],
  setSelectedPartitions = () => {},
  partitionMode = 'include',
  setPartitionMode = () => {},
  dresUsername,
  isMuted,
  setIsMuted,
  getHistoryEntries = () => [],
  onRestoreHistory = () => {},
  onClearHistory = () => {},
  audioVolume = 1,
  setAudioVolume = () => {},
  audioDuration = 0,
  setAudioDuration = () => {},
  audioList = [],
  currentAudioIndex = 0,
  onNextAudio = () => {},
  onPrevAudio = () => {},
  onUploadAudio = () => {},
  onStopAudio = () => {},
}) {
  const [isThemeOpen, setIsThemeOpen] = useState(false);
  const themeRef = useRef(null);
  const [isModelsOpen, setIsModelsOpen] = useState(false);
  const modelsRef = useRef(null);
  const [isPartitionsOpen, setIsPartitionsOpen] = useState(false);
  const partitionsRef = useRef(null);
  const [isDresModeOpen, setIsDresModeOpen] = useState(false);
  const dresModeRef = useRef(null);
  const [isHistoryOpen, setIsHistoryOpen] = useState(false);
  const historyRef = useRef(null);
  const [isAudioOpen, setIsAudioOpen] = useState(false);
  const audioRef = useRef(null);
  const activeThemeMeta = THEME_META[theme] || THEME_META.dark;

  useEffect(() => {
    const handleClickOutside = (event) => {
      if (themeRef.current && !themeRef.current.contains(event.target)) {
        setIsThemeOpen(false);
      }
      if (modelsRef.current && !modelsRef.current.contains(event.target)) {
        setIsModelsOpen(false);
      }
      if (partitionsRef.current && !partitionsRef.current.contains(event.target)) {
        setIsPartitionsOpen(false);
      }
      if (dresModeRef.current && !dresModeRef.current.contains(event.target)) {
        setIsDresModeOpen(false);
      }
      if (historyRef.current && !historyRef.current.contains(event.target)) {
        setIsHistoryOpen(false);
      }
      if (audioRef.current && !audioRef.current.contains(event.target)) {
        setIsAudioOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  return (
    <div className="relative w-full min-h-[52px] shrink-0 px-3 sm:px-5 py-1.5 flex flex-row items-center justify-between bg-[var(--card-bg)] border-b border-[var(--border-color)] backdrop-blur-xl backdrop-saturate-150 z-[100] transition-all duration-300 animate-slideDown gap-2 min-w-0">

      {/* Brand & Left Navigation - Always pinned to Line 1 Top Left */}
      <div className="flex items-center gap-2 sm:gap-3 shrink-0">
        {/* Mobile menu toggle */}
        <button
          onClick={onToggleMobileMenu}
          className="md:hidden flex w-8 h-8 rounded-xl border border-[var(--border-color)] text-[var(--text-secondary)] items-center justify-center hover:bg-[var(--glass-bg)] active:scale-95 transition-all shrink-0"
        >
          <i className="fas fa-bars"></i>
        </button>

        <div className="flex items-center gap-2 cursor-pointer group shrink-0">
          <div className="h-9 w-9 sm:h-11 sm:w-11 flex items-center justify-center flex-shrink-0 transition-all duration-300 ease-spring group-hover:scale-105 group-hover:rotate-3 drop-shadow-md">
            <img src="/logo2.png" alt="Logo" className="h-full w-full object-contain" />
          </div>
          <div className="leading-tight hidden sm:block transition-transform duration-300 group-hover:translate-x-0.5">
            <div className="text-lg font-bold text-[var(--text-primary)] tracking-tight">OpenCubee2</div>
            <div className="flex items-center gap-1.5 text-[10px] font-medium text-[var(--text-secondary)] tracking-normal mt-0.5">
              <span>
                {username
                  ? <span style={{ color: userColor }}>{username}</span>
                  : <span>Guest</span>
                }
              </span>
              {timingInfo && (
                <span
                  className="inline-flex items-center gap-1 rounded-md border border-[var(--border-color)] bg-[var(--glass-bg)] px-1.5 py-0.5"
                  title="Server time"
                >
                  <i className="fas fa-gauge-high text-[9px] text-[var(--accent-primary)]"></i>
                  <span className="font-mono text-[var(--text-primary)]">
                    {timingInfo.total_request_s?.toFixed(3)}s
                  </span>
                </span>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Action Buttons Toolbar - Fills Line 1 beside logo, extra buttons wrap to Line 2 on the right */}
      <div className="flex gap-1 sm:gap-2 items-center flex-wrap justify-end ml-auto flex-1 min-w-0 py-0.5">
        {/* Theme Selector */}
        <div className="relative flex items-center group shrink-0" ref={themeRef}>
          <button
            onClick={() => setIsThemeOpen(!isThemeOpen)}
            data-topbar-button="true"
            className={`${toolBtnBaseClasses()} ${toolBtnStateClasses(false)}`}
            title="Change theme"
          >
            <i className={`${activeThemeMeta.icon} ${theme === 'jujutsu' ? 'text-[12px]' : 'text-[11px]'}`}></i>
            <span className="hidden sm:inline">{activeThemeMeta.label}</span>
          </button>

          <div
            className={`absolute top-[calc(100%+6px)] left-0 min-w-[140px] flex flex-col ${theme === 'jujutsu' ? 'rounded-xl overflow-hidden' : 'rounded-xl'} border border-[var(--border-color)] shadow-xl transition-all duration-200 origin-top-left z-50 py-1 ${isThemeOpen ? 'opacity-100 scale-100 visible' : 'opacity-0 scale-95 invisible'} ${theme === 'jujutsu' ? 'bg-[#5b40c2]' : 'bg-[var(--bg-secondary)]'}`}
          >
            {THEME_ORDER.map(t => (
              <button
                key={t}
                onClick={() => {
                  setTheme(t);
                  setIsThemeOpen(false);
                }}
                className={`text-left px-3.5 py-1.5 text-xs transition-colors duration-150 flex items-center gap-2 ${theme === t ? (theme === 'jujutsu' ? 'bg-[#795ceb] text-white font-bold' : 'bg-[var(--glass-bg)] text-[var(--text-primary)] font-semibold') : (theme === 'jujutsu' ? 'text-white hover:bg-[#684dd4]' : 'text-[var(--text-secondary)] hover:bg-[var(--glass-bg)] hover:text-[var(--text-primary)]')}`}
              >
                <i className={THEME_META[t].icon + ' text-[10px]'}></i>
                {THEME_META[t].label}
              </button>
            ))}
          </div>
        </div>

        {/* Embedding Models Selector */}
        <div className="relative flex items-center group shrink-0" ref={modelsRef}>
          <button
            onClick={() => setIsModelsOpen(!isModelsOpen)}
            data-topbar-button="true"
            className={`${toolBtnBaseClasses()} ${toolBtnStateClasses(false)}`}
            title="Select Embedding Models"
          >
            <i className={`fas fa-layer-group ${theme === 'jujutsu' ? 'text-[12px]' : 'text-[11px]'}`}></i>
            <span className="hidden sm:inline">Models</span>
          </button>

          <div
            className={`absolute top-[calc(100%+6px)] right-0 min-w-[150px] flex flex-col ${theme === 'jujutsu' ? 'rounded-xl overflow-hidden' : 'rounded-xl'} border border-[var(--border-color)] shadow-xl transition-all duration-200 origin-top-right z-50 py-1 ${isModelsOpen ? 'opacity-100 scale-100 visible' : 'opacity-0 scale-95 invisible'} ${theme === 'jujutsu' ? 'bg-[#5b40c2]' : 'bg-[var(--bg-secondary)]'}`}
          >
            {SEARCH_MODEL_OPTIONS.map((model) => {
              const selectedModels = Array.isArray(searchModel) ? searchModel : DEFAULT_SEARCH_MODEL;
              const active = selectedModels.includes(model.value);
              return (
                <button
                  key={model.value}
                  onClick={() => {
                    const nextModels = active ? selectedModels.filter(m => m !== model.value) : [...selectedModels, model.value];
                    setSearchModel?.(nextModels.length > 0 ? nextModels : DEFAULT_SEARCH_MODEL);
                  }}
                  className={`text-left px-3.5 py-1.5 text-xs transition-colors duration-150 flex items-center gap-2 ${active ? (theme === 'jujutsu' ? 'bg-[#795ceb] text-white font-bold' : 'bg-[var(--glass-bg)] text-[var(--text-primary)] font-semibold') : (theme === 'jujutsu' ? 'text-white hover:bg-[#684dd4]' : 'text-[var(--text-secondary)] hover:bg-[var(--glass-bg)] hover:text-[var(--text-primary)]')}`}
                >
                  <i className={`${model.icon} text-xs w-4 text-center`}></i>
                  <span className="flex-grow">{model.label}</span>
                  {active && <i className="fas fa-check text-[10px] text-emerald-400"></i>}
                </button>
              );
            })}
          </div>
        </div>

        {/* Partition Selector */}
        <div className="relative flex items-center group shrink-0" ref={partitionsRef}>
          <button
            onClick={() => setIsPartitionsOpen(!isPartitionsOpen)}
            data-topbar-button="true"
            className={`${toolBtnBaseClasses()} ${toolBtnStateClasses(selectedPartitions.length > 0)}`}
            title="Filter by Partitions"
          >
            <i className={`fas fa-filter ${theme === 'jujutsu' ? 'text-[12px]' : 'text-[11px]'}`}></i>
            <span className="hidden sm:inline">Partitions {selectedPartitions.length > 0 ? `(${selectedPartitions.length})` : ''}</span>
          </button>

          <div
            className={`absolute top-[calc(100%+6px)] right-0 min-w-[200px] flex flex-col ${theme === 'jujutsu' ? 'rounded-xl overflow-hidden' : 'rounded-xl'} border border-[var(--border-color)] shadow-xl transition-all duration-200 origin-top-right z-50 py-1 ${isPartitionsOpen ? 'opacity-100 scale-100 visible' : 'opacity-0 scale-95 invisible'} ${theme === 'jujutsu' ? 'bg-[#5b40c2]' : 'bg-[var(--bg-secondary)]'}`}
          >
            <div className="px-3 py-1 mb-1 border-b border-[var(--border-color)] text-[10px] font-semibold text-[var(--text-secondary)] uppercase tracking-wider flex justify-between items-center">
              <span>Filter Videos</span>
              {selectedPartitions.length > 0 && (
                <div className="flex items-center gap-1 bg-[var(--glass-bg)] px-1.5 py-0.5 rounded-full cursor-pointer hover:bg-[var(--border-color)] transition-colors" onClick={(e) => { e.stopPropagation(); setPartitionMode?.(partitionMode === 'include' ? 'exclude' : 'include'); }}>
                  <span className="text-[9px]">{partitionMode === 'include' ? 'INCLUDE' : 'EXCLUDE'}</span>
                  <i className={`fas ${partitionMode === 'include' ? 'fa-check text-emerald-400' : 'fa-xmark text-red-400'} text-[9px]`}></i>
                </div>
              )}
            </div>
            {PARTITIONS_OPTIONS.map((partition) => {
              const active = selectedPartitions.includes(partition.value);
              return (
                <button
                  key={partition.value}
                  onClick={() => {
                    const nextPartitions = active 
                      ? selectedPartitions.filter(p => p !== partition.value) 
                      : [...selectedPartitions, partition.value];
                    setSelectedPartitions(nextPartitions);
                  }}
                  className={`text-left px-3.5 py-1.5 text-xs transition-colors duration-150 flex items-center gap-2 ${active ? (theme === 'jujutsu' ? 'bg-[#795ceb] text-white font-bold' : (partitionMode === 'include' ? 'bg-[var(--glass-bg)] text-emerald-400 font-semibold' : 'bg-[var(--glass-bg)] text-red-400 font-semibold')) : (theme === 'jujutsu' ? 'text-white hover:bg-[#684dd4]' : 'text-[var(--text-secondary)] hover:bg-[var(--glass-bg)] hover:text-[var(--text-primary)]')}`}
                >
                  <i className={`${partition.icon} text-xs w-4 text-center`}></i>
                  <span className="flex-grow">{partition.label}</span>
                  {active && <i className={`fas ${partitionMode === 'include' ? 'fa-check text-emerald-400' : 'fa-xmark text-red-400'} text-[10px]`}></i>}
                </button>
              );
            })}
          </div>
        </div>

        <div className="w-[1px] h-4 bg-[var(--border-color)] opacity-40 shrink-0 -mx-0.5 hidden sm:block" />

        {/* Shortcuts & Utilities */}
        <ToolBtn onClick={() => onOpenModal('settings')} icon="fas fa-sliders" label="Settings" theme={theme} />
        <div className="relative flex items-center shrink-0">
          <ToolBtn onClick={onToggleTimeRanges} icon="fas fa-clock" label="Time" active={timeRangeActive || showTimeRanges} title="Filter time ranges in seconds (Alt+5)" theme={theme} responsive={false} />
          {showTimeRanges && (
            <div className="absolute right-0 top-full mt-2 w-80 p-3 rounded-xl border border-[var(--border-color)] bg-[var(--card-bg)] shadow-xl text-[var(--text-primary)] z-[120]">
              <label htmlFor="time-range-input" className="block text-xs font-semibold mb-2">Time ranges (seconds)</label>
              <input id="time-range-input" autoFocus value={timeRangeDraft} onChange={e => onTimeRangeChange(e.target.value)} onKeyDown={e => { e.stopPropagation(); if (e.key === 'Escape' || e.key === 'Enter') onToggleTimeRanges(); }} placeholder="0-16; 32-35" className="w-full rounded border border-[var(--border-color)] bg-[var(--glass-bg)] px-3 py-2 text-sm" />
              <p className="text-xs mt-2 text-[var(--text-secondary)]">Automatically filters frames. Separate ranges with ;. Clear to remove the filter.</p>
              {timeRangeError && <p role="alert" className="text-red-500 text-xs mt-2">{timeRangeError}</p>}
            </div>
          )}
        </div>
        <ToolBtn
          onClick={() => setTranslationMode(translationMode === 'llm' ? 'gg' : translationMode === 'gg' ? 'off' : 'llm')}
          icon={translationMode === 'gg' ? 'fab fa-google' : 'fas fa-language'}
          label={translationMode === 'llm' ? 'Auto Translate' : translationMode === 'gg' ? 'ggTrans' : 'Translate: OFF'}
          active={translationMode !== 'off'}
          title={
            translationMode === 'llm'
              ? 'Translation: Auto Translate (LLM) (Alt + A)'
              : translationMode === 'gg'
              ? 'Translation: ggTrans (Google) (Alt + A)'
              : 'Translation: OFF (Alt + A)'
          }
          theme={theme}
        />

        <div className="w-[1px] h-4 bg-[var(--border-color)] opacity-40 shrink-0 -mx-0.5 hidden sm:block" />

        {/* Search Mode Toggles */}
        <ToolBtn
          onClick={onToggleAdvancedAsr}
          icon="fas fa-paragraph"
          label={advancedAsrMode === 'semantic' ? 'Adv ASR: Sem' : 'Adv ASR'}
          active={advancedAsrMode === 'semantic'}
          title={
            advancedAsrMode === 'semantic'
              ? 'Advanced ASR: Semantic chunks enabled (Click or Ctrl + Q to disable)'
              : 'Advanced ASR: Off (Click or Ctrl + Q to enable Semantic ASR)'
          }
          theme={theme}
        />
        <ToolBtn onClick={() => setShowTrake(!showTrake)} icon="fas fa-stream" label="Trake" active={showTrake} theme={theme} />
        <ToolBtn onClick={() => setIsClustered(!isClustered)} icon="fas fa-object-group" label="Cluster" active={isClustered} theme={theme} />
        
        {/* History Dropdown */}
        <div className="relative flex items-center group shrink-0" ref={historyRef}>
          <button
            onClick={() => setIsHistoryOpen(!isHistoryOpen)}
            data-topbar-button="true"
            className={`${toolBtnBaseClasses()} ${toolBtnStateClasses(false)}`}
            title="Search History"
          >
            <i className={`fas fa-history ${theme === 'jujutsu' ? 'text-[12px]' : 'text-[11px]'}`}></i>
            <span className="hidden sm:inline">History</span>
          </button>

          <div
            className={`absolute top-[calc(100%+6px)] right-0 w-[280px] flex flex-col ${theme === 'jujutsu' ? 'rounded-xl overflow-hidden' : 'rounded-xl'} border border-[var(--border-color)] shadow-2xl transition-all duration-200 origin-top-right z-50 py-1 ${isHistoryOpen ? 'opacity-100 scale-100 visible' : 'opacity-0 scale-95 invisible'} ${theme === 'jujutsu' ? 'bg-[#5b40c2]' : 'bg-[var(--bg-secondary)]'} max-h-[70vh] overflow-y-auto`}
          >
            {getHistoryEntries().length > 0 ? (
              <>
                {[...getHistoryEntries()].reverse().map((entry, index) => {
                  const stages = entry.snapshot?.stages || [];
                  const numStages = stages.length;
                  const isMulti = numStages > 1;
                  
                  const previewStages = stages.slice(0, 2);
                  const hasMorePreview = numStages > 2;

                  return (
                    <button
                      key={entry.id}
                      onClick={() => {
                        onRestoreHistory(entry.id);
                        setIsHistoryOpen(false);
                      }}
                      className={`text-left p-3 text-xs transition-colors duration-150 flex flex-col gap-1.5 border-b border-[var(--border-color)] ${theme === 'jujutsu' ? 'text-white hover:bg-[#684dd4]' : 'text-[var(--text-secondary)] hover:bg-[var(--glass-bg)] hover:text-[var(--text-primary)]'}`}
                      title={`Restore search ${entry.id}`}
                    >
                      <div className="flex items-center justify-between w-full mb-0.5">
                        <span className={`text-[10px] uppercase font-bold tracking-wider flex items-center gap-1.5 ${isMulti ? (theme === 'jujutsu' ? 'text-blue-200' : 'text-blue-400') : 'opacity-70'}`}>
                          <i className={`fas ${isMulti ? 'fa-layer-group' : 'fa-search'}`}></i>
                          {isMulti ? `Temporal (${numStages})` : 'Single Stage'}
                        </span>
                        <span className="text-[9px] opacity-40 font-mono">{entry.id.substring(0, 6)}</span>
                      </div>
                      
                      <div className={`flex flex-col gap-1.5 w-full pl-2 border-l-[1.5px] ${theme === 'jujutsu' ? 'border-white/20' : 'border-[var(--border-color)]'} opacity-90`}>
                        {previewStages.map((s, i) => {
                          const isImage = s.queryType === 'image';
                          const text = isImage ? s.imageText : s.queryText;
                          const hasImagePreview = isImage && !!s.imagePreview;
                          return (
                            <div key={i} className="flex items-start gap-1.5 w-full">
                              {hasImagePreview ? (
                                <img src={s.imagePreview} className="w-5 h-5 object-cover rounded shadow-sm shrink-0 border border-white/10" alt="Query Thumbnail" />
                              ) : (
                                <i className={`fas ${isImage ? 'fa-image text-emerald-400' : 'fa-font text-purple-400'} mt-[3px] text-[9px] shrink-0`}></i>
                              )}
                              <span className={`font-medium truncate w-full text-[11px] leading-tight ${hasImagePreview ? 'mt-0.5' : ''}`}>
                                {text ? text : (hasImagePreview ? <span className="italic opacity-60">Similarity Image</span> : <span className="italic opacity-40">Empty query</span>)}
                              </span>
                            </div>
                          );
                        })}
                        {hasMorePreview && (
                          <div className="text-[9px] opacity-60 italic ml-4">+ {numStages - 2} more stage(s)</div>
                        )}
                      </div>
                    </button>
                  );
                })}
                <button
                  onClick={() => {
                    onClearHistory();
                    setIsHistoryOpen(false);
                  }}
                  className={`text-center p-2 text-xs transition-colors duration-150 flex items-center justify-center gap-1.5 font-semibold ${theme === 'jujutsu' ? 'text-red-300 hover:bg-red-500/20' : 'text-red-500 hover:bg-red-500/10'}`}
                >
                  <i className="fas fa-trash-alt text-[10px]"></i>
                  Clear History
                </button>
              </>
            ) : (
              <div className="px-3.5 py-4 text-xs text-[var(--text-secondary)] text-center">
                <i className="fas fa-history text-2xl mb-2 opacity-20 block"></i>
                <span className="italic opacity-70">No history yet</span>
              </div>
            )}
          </div>
        </div>

        <ToolBtn onClick={() => setIsAmbiguous(!isAmbiguous)} icon="fas fa-random" label="Ambiguous" active={isAmbiguous} theme={theme} />
        <ToolBtn
          onClick={() => setDropSimilarMode(!dropSimilarMode)}
          icon="fas fa-trash-can"
          label="Drop"
          active={dropSimilarMode}
          title={dropSimilarMode
            ? `Drop mode ON: click a result to review ${((Array.isArray(searchModel) ? searchModel : [searchModel]).filter(Boolean).map((model) => SEARCH_MODEL_OPTIONS.find((option) => option.value === model)?.label || model).join(' + ')) || 'selected model'} matches > 0.90, then confirm`
            : 'Preview similar frames using the current search model(s) before a shared Drop'}
          theme={theme}
        />

        <div className="w-[1px] h-4 bg-[var(--border-color)] opacity-40 shrink-0 -mx-0.5 hidden sm:block" />

        {/* Integration & System */}
        {dresSessionId ? (
          <div className="flex items-center gap-1.5 shrink-0">
            <div className="relative flex items-center group" ref={dresModeRef}>
              <button
                onClick={() => setIsDresModeOpen(!isDresModeOpen)}
                data-topbar-button="true"
                className={`${toolBtnBaseClasses()} ${toolBtnStateClasses(false)}`}
                title="DRES Submit Mode (Alt + Q to switch KIS/QA)"
              >
                <i className={`fas fa-paper-plane ${theme === 'jujutsu' ? 'text-[12px]' : 'text-[11px]'}`}></i>
                <span className="hidden sm:inline">{dresMode}</span>
              </button>

              <div
                className={`absolute top-[calc(100%+6px)] right-0 min-w-[120px] flex flex-col ${theme === 'jujutsu' ? 'rounded-xl overflow-hidden' : 'rounded-xl'} border border-[var(--border-color)] shadow-xl transition-all duration-200 origin-top-right z-50 py-1 ${isDresModeOpen ? 'opacity-100 scale-100 visible' : 'opacity-0 scale-95 invisible'} ${theme === 'jujutsu' ? 'bg-[#5b40c2]' : 'bg-[var(--bg-secondary)]'}`}
              >
                {['KIS', 'QA'].map((mode) => (
                  <button
                    key={mode}
                    onClick={() => {
                      setDresMode(mode);
                      setIsDresModeOpen(false);
                    }}
                    className={`text-left px-3.5 py-1.5 text-xs transition-colors duration-150 flex items-center gap-2 ${dresMode === mode ? (theme === 'jujutsu' ? 'bg-[#795ceb] text-white font-bold' : 'bg-[var(--glass-bg)] text-[var(--text-primary)] font-semibold') : (theme === 'jujutsu' ? 'text-white hover:bg-[#684dd4]' : 'text-[var(--text-secondary)] hover:bg-[var(--glass-bg)] hover:text-[var(--text-primary)]')}`}
                  >
                    <span className="flex-grow">{mode} Mode</span>
                    {dresMode === mode && <i className="fas fa-check text-[10px] text-emerald-400"></i>}
                  </button>
                ))}
              </div>
            </div>

            <button
              onClick={onOpenDresLogin}
              data-topbar-button="true"
              className={`${toolBtnBaseClasses()} bg-emerald-500/10 text-emerald-400 border-emerald-500/30 hover:bg-emerald-500/20`}
              title="DRES Session Active (Click to view session/logout)"
            >
              <i className="fas fa-plug text-[11px]"></i>
              <span className="hidden sm:inline">{dresUsername || 'Dres'}</span>
            </button>
          </div>
        ) : (
          <button
            onClick={onOpenDresLogin}
            data-topbar-button="true"
            className={`${toolBtnBaseClasses()} ${toolBtnStateClasses(false)}`}
            title="DRES Login"
          >
            <i className="fas fa-plug text-[11px]"></i>
            <span className="hidden sm:inline">Dres</span>
          </button>
        )}

        <div className="relative flex items-center group shrink-0" ref={audioRef}>
          <button
            onClick={() => setIsAudioOpen(!isAudioOpen)}
            data-topbar-button="true"
            className={`${toolBtnBaseClasses()} ${toolBtnStateClasses(false)}`}
            title="Audio Settings"
          >
            <i className={`fas fa-music ${theme === 'jujutsu' ? 'text-[12px]' : 'text-[11px]'}`}></i>
          </button>
          <div
            className={`absolute top-[calc(100%+6px)] right-0 w-[260px] flex flex-col ${theme === 'jujutsu' ? 'rounded-xl overflow-hidden' : 'rounded-xl'} border border-[var(--border-color)] shadow-xl transition-all duration-200 origin-top-right z-[150] p-3 gap-3 ${isAudioOpen ? 'opacity-100 scale-100 visible' : 'opacity-0 scale-95 invisible'} ${theme === 'jujutsu' ? 'bg-[#5b40c2]' : 'bg-[var(--bg-secondary)]'}`}
          >
            <div className="flex items-center justify-between">
              <label className="text-xs font-semibold text-[var(--text-primary)]">Volume ({Math.round(audioVolume * 100)}%)</label>
              <button onClick={onStopAudio} className="text-[10px] bg-red-500/20 hover:bg-red-500/40 text-red-500 px-2 py-0.5 rounded font-bold uppercase transition flex items-center gap-1">
                <i className="fas fa-stop"></i> Stop
              </button>
            </div>
            <input
              type="range"
              min="0"
              max="1"
              step="0.01"
              value={audioVolume}
              onChange={(e) => setAudioVolume(parseFloat(e.target.value))}
              className="w-full h-1.5 rounded-lg appearance-none cursor-pointer bg-[var(--glass-bg)] accent-[var(--accent-primary)]"
            />
            
            <div className="flex flex-col gap-1">
              <label className="text-xs font-semibold text-[var(--text-primary)]">Duration (seconds)</label>
              <input
                type="number"
                min="0"
                value={audioDuration}
                onChange={(e) => setAudioDuration(parseInt(e.target.value) || 0)}
                placeholder="0 = Full song"
                className="w-full rounded border border-[var(--border-color)] bg-[var(--glass-bg)] px-2 py-1 text-xs text-[var(--text-primary)] outline-none focus:border-[var(--accent-primary)]"
              />
              <span className="text-[9px] text-[var(--text-secondary)]">0 means play full song</span>
            </div>

            <div className="flex flex-col gap-1 mt-1">
              <div className="flex items-center justify-between">
                <label className="text-xs font-semibold text-[var(--text-primary)]">Currently Playing ({audioList?.length || 0})</label>
                <label className="text-[10px] bg-emerald-500/20 hover:bg-emerald-500/40 text-emerald-500 px-2 py-0.5 rounded font-bold cursor-pointer transition">
                  <i className="fas fa-upload mr-1"></i> Add
                  <input type="file" accept=".mp3" multiple className="hidden" onChange={(e) => e.target.files.length && onUploadAudio(e.target.files)} />
                </label>
              </div>
              <div className="flex items-center justify-between mt-1 border border-[var(--border-color)] rounded p-1 bg-[var(--card-bg)] shadow-inner">
                {audioList?.length > 0 ? (
                  <>
                    <button 
                      onClick={onPrevAudio} 
                      className="text-xs text-[var(--accent-primary)] hover:bg-[var(--glass-bg)] hover:text-white p-1.5 rounded-full transition-all active:scale-95" 
                      title="Previous Track"
                    >
                      <i className="fas fa-backward-step"></i>
                    </button>
                    <div className="flex-1 text-[11px] text-[var(--text-secondary)] truncate px-2 text-center" title={audioList[currentAudioIndex]}>
                      <i className="fas fa-music mr-2 opacity-70 text-[var(--accent-primary)]"></i>
                      <span className="font-medium text-emerald-400">{audioList[currentAudioIndex]}</span>
                    </div>
                    <button 
                      onClick={onNextAudio} 
                      className="text-xs text-[var(--accent-primary)] hover:bg-[var(--glass-bg)] hover:text-white p-1.5 rounded-full transition-all active:scale-95" 
                      title="Next Track"
                    >
                      <i className="fas fa-forward-step"></i>
                    </button>
                  </>
                ) : (
                  <div className="text-[10px] text-center italic opacity-50 py-1 w-full">No MP3s found</div>
                )}
              </div>
            </div>
          </div>
        </div>

        <button
          onClick={onReset}
          data-topbar-button="true"
          className={`${toolBtnBaseClasses()} ${toolBtnStateClasses(false)} group hover:text-red-300 hover:border-red-400/40 hover:bg-red-500/10`}
          title="Reset search"
        >
          <i className="fas fa-redo-alt text-[11px] transition-transform duration-500 group-hover:-rotate-180"></i>
          <span className="hidden sm:inline">Reset</span>
        </button>

      </div>
    </div>
  );
}

export default React.memo(TopToolbar);
