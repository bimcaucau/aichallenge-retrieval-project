import { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import toast, { Toaster } from 'react-hot-toast';
import TopToolbar from './components/TopToolbar';
import LeftSearchPanel from './components/LeftSearchPanel';
import RightResultsPanel from './components/RightResultsPanel';
import AgentBottomPanel from './components/AgentBottomPanel';
import UsernameModal from './components/modals/UsernameModal';
import VideoPreviewModal from './components/modals/VideoPreviewModal';
import FrameContextModal from './components/modals/FrameContextModal';
import TrakeFramePreviewSidebar from './components/TrakeFramePreviewSidebar';
import HelpModal from './components/modals/HelpModal';
import DresLoginModal from './components/modals/DresLoginModal';
import DresSubmitModal from './components/modals/DresSubmitModal';
import SettingsModal from './components/modals/SettingsModal';
import FrameZoomModal from './components/modals/FrameZoomModal';
import DropFramesPreviewModal from './components/modals/DropFramesPreviewModal';
import { BASE_URL, enhanceQuery, dropSimilarFrames, previewDropSimilarFrames, searchSingle, searchTemporal, searchSemanticAsr, getWsUrl, DRES_BASE_URL, getAudioList, getAudioFileUrl, uploadAudioFiles, runMultiAgentSearch } from './api';
import { getImageUrl } from './utils/imageUrl';
import { SearchScopeContext } from './utils/searchScope';
import { getDresFrameNumber, extractVideoId } from './utils/frameNumber';

const TRANSLATION_MODES = new Set(['off', 'llm', 'gg']);

const createEmptyStage = () => ({
  id: Date.now(),
  queryText: '',
  ocrText: '',
  asrText: '',
  ocrActive: true,
  asrActive: true,
  queryType: 'text',
  options: { enhance: false },
  spatialRegion: 'auto',
  spatialOnly: false,
});

const SPATIAL_SHORTCUTS = {
  Digit1: { region: 'left', label: 'Left' },
  Numpad1: { region: 'left', label: 'Left' },
  Digit2: { region: 'right', label: 'Right' },
  Numpad2: { region: 'right', label: 'Right' },
  Digit3: { region: 'top', label: 'Top' },
  Numpad3: { region: 'top', label: 'Top' },
  Digit4: { region: 'bottom', label: 'Bottom' },
  Numpad4: { region: 'bottom', label: 'Bottom' },
};

const getStageSpatialRegion = (stage = {}) => {
  const region = stage.spatialRegion || stage.spatial_region || 'auto';
  return ['left', 'right', 'top', 'bottom', 'top_left', 'top_right', 'bottom_left', 'bottom_right'].includes(region)
    ? region : 'auto';
};

const isStageSpatialOnly = (stage = {}) => stage.spatialOnly === true && getStageSpatialRegion(stage) !== 'auto';

const formatFinalQuery = (stage = {}) => {
  const primary = stage.queryType === 'image'
    ? (stage.imageText || '').trim()
    : (stage.queryText || '').trim();
  const parts = [
    primary,
    stage.ocrActive && stage.ocrText?.trim() ? `OCR: ${stage.ocrText.trim()}` : null,
    stage.asrActive && stage.asrText?.trim() ? `ASR: ${stage.asrText.trim()}` : null,
  ].filter(Boolean);
  return parts.join(' | ');
};

const hasStageSearchInput = (stage = {}) => Boolean(
  (stage.queryType === 'image'
    ? stage.tempImageName || stage.imageText?.trim()
    : stage.queryText?.trim())
  || (stage.ocrActive && stage.ocrText?.trim())
  || (stage.asrActive && stage.asrText?.trim())
);

const MAX_GO_BACK_STEPS = 10;
const WORKSPACE_HISTORY_STORAGE_KEY = 'opencubee2.workspaceHistory';
const WORKSPACE_HISTORY_STATE_KEY = 'opencubee2WorkspaceId';
const AMBIGUOUS_DEFAULT_MIGRATION_KEY = 'opencubee2.ambiguousDefault.v1';

const getShotKey = (shot = {}) => shot.filepath || shot.frame_name || shot.url || '';

const cloneState = (value) => {
  if (typeof structuredClone === 'function') {
    return structuredClone(value);
  }
  return JSON.parse(JSON.stringify(value));
};

const createHistoryId = () => `${Date.now()}-${Math.random().toString(36).slice(2)}`;
const THEME_OPTIONS = ['normal', 'dark', 'light', 'blue', 'neon', 'jujutsu', 'random'];
const RANDOM_THEME_OPTIONS = ['normal', 'dark', 'light', 'blue', 'neon', 'jujutsu'];
export const SEARCH_MODEL_OPTIONS = [
  { value: 'beit3', label: 'BEiT-3', icon: 'fas fa-cubes' },
  { value: 'bge', label: 'BGE-VL', icon: 'fas fa-language' },
  { value: 'fgclip2', label: 'FG-CLIP 2', icon: 'fas fa-image' },
  { value: 'siglip2_naflex', label: 'SigLIP2 NAFlex', icon: 'fas fa-bolt' },
];
export const DEFAULT_SEARCH_MODEL = ['beit3'];

const normalizeSearchModel = (values, fallback = []) => {
  if (!Array.isArray(values)) {
    const valStr = String(values);
    if (valStr === 'all') return ['bge', 'beit3', 'fgclip2', 'siglip2_naflex'];
    if (valStr === 'both') return ['bge', 'beit3'];
    if (SEARCH_MODEL_OPTIONS.some((o) => o.value === valStr)) return [valStr];
    return fallback;
  }
  const valid = values.filter(v => SEARCH_MODEL_OPTIONS.some(o => o.value === v));
  return valid.length > 0 ? valid : fallback;
};

const buildSearchModelPayload = (values) => {
  const selectedModels = normalizeSearchModel(values, DEFAULT_SEARCH_MODEL);
  if (!selectedModels || selectedModels.length === 0) return null;
  const weight = 1 / selectedModels.length;
  return {
    models: selectedModels,
    model_weights: selectedModels.reduce((acc, model) => ({ ...acc, [model]: weight }), {}),
  };
};

const readWorkspaceHistory = () => {
  try {
    const raw = sessionStorage.getItem(WORKSPACE_HISTORY_STORAGE_KEY);
    if (!raw) return { entries: [], currentId: null };
    const parsed = JSON.parse(raw);
    return {
      entries: Array.isArray(parsed.entries) ? parsed.entries : [],
      currentId: parsed.currentId || null,
    };
  } catch {
    return { entries: [], currentId: null };
  }
};

const writeWorkspaceHistory = (store) => {
  try {
    sessionStorage.setItem(WORKSPACE_HISTORY_STORAGE_KEY, JSON.stringify(store));
  } catch (err) {
    console.warn('Failed to write workspace history to sessionStorage (quota exceeded):', err);
    if (store && Array.isArray(store.entries) && store.entries.length > 1) {
      try {
        const prunedStore = {
          ...store,
          entries: store.entries.slice(-3),
        };
        sessionStorage.setItem(WORKSPACE_HISTORY_STORAGE_KEY, JSON.stringify(prunedStore));
      } catch (_) {
        try {
          sessionStorage.removeItem(WORKSPACE_HISTORY_STORAGE_KEY);
        } catch (_) { }
      }
    }
  }
};

export default function App() {
  const [username, setUsername] = useState(sessionStorage.getItem('username') || '');
  const [userColor, setUserColor] = useState(sessionStorage.getItem('userColor') || '');
  const [showUserModal, setShowUserModal] = useState(!sessionStorage.getItem('username'));

  const [theme, setTheme] = useState(() => {
    const savedTheme = localStorage.getItem('videoSearchTheme') || 'dark';
    return THEME_OPTIONS.includes(savedTheme) ? savedTheme : 'dark';
  });
  const [randomTheme, setRandomTheme] = useState(() => RANDOM_THEME_OPTIONS[Math.floor(Math.random() * RANDOM_THEME_OPTIONS.length)]);
  const effectiveTheme = theme === 'random' ? randomTheme : theme;
  const [showTrake, setShowTrake] = useState(false);
  const [showAgentPanel, setShowAgentPanel] = useState(false);
  const [agentFrames, setAgentFrames] = useState([]);
  const [agentLoading, setAgentLoading] = useState(false);
  const [agentQuery, setAgentQuery] = useState('');
  const [isClustered, setIsClustered] = useState(false);
  const [isAmbiguous, setIsAmbiguous] = useState(true);
  const [advancedAsrMode, setAdvancedAsrMode] = useState(() => {
    const saved = localStorage.getItem('opencubee_advanced_asr_mode');
    return saved === 'semantic' ? 'semantic' : 'off';
  });

  const toggleAdvancedAsrMode = useCallback(() => {
    setAdvancedAsrMode(prev => {
      const next = prev === 'semantic' ? 'off' : 'semantic';
      localStorage.setItem('opencubee_advanced_asr_mode', next);
      toast.success(
        next === 'semantic'
          ? 'Advanced ASR: Enabled (Semantic chunks)'
          : 'Advanced ASR: OFF (Normal joint search)',
        { id: 'adv-asr-toast' }
      );
      return next;
    });
  }, []);

  const [asrSearchMode, setAsrSearchMode] = useState(() => localStorage.getItem('opencubee_asr_search_mode') || 'hybrid');
  const [meilisearchWeight, setMeilisearchWeight] = useState(() => {
    const val = localStorage.getItem('opencubee_meilisearch_weight');
    return val !== null ? parseFloat(val) : 0.5;
  });
  const [milvusWeight, setMilvusWeight] = useState(() => {
    const val = localStorage.getItem('opencubee_milvus_weight');
    return val !== null ? parseFloat(val) : 0.5;
  });

  useEffect(() => {
    localStorage.setItem('opencubee_advanced_asr_mode', advancedAsrMode);
    localStorage.setItem('opencubee_asr_search_mode', asrSearchMode);
    localStorage.setItem('opencubee_meilisearch_weight', meilisearchWeight);
    localStorage.setItem('opencubee_milvus_weight', milvusWeight);
  }, [advancedAsrMode, asrSearchMode, meilisearchWeight, milvusWeight]);

  // Mobile responsive menu toggle
  const [isMobileMenuOpen, setIsMobileMenuOpen] = useState(false);

  const [activeModal, setActiveModal] = useState(null);
  const [previewVideoData, setPreviewVideoData] = useState(null);
  const [zoomedImage, setZoomedImage] = useState(null);
  const [contextShot, setContextShot] = useState(null);
  const handleZoom = useCallback((shotOrUrl) => {
    if (!shotOrUrl) return;
    if (typeof shotOrUrl === 'object') {
      const url = shotOrUrl.url || getImageUrl(shotOrUrl.frame_name || shotOrUrl.filepath);
      const frameName = shotOrUrl.frame_name || '';
      setZoomedImage({ url, frameName });
    } else {
      setZoomedImage(shotOrUrl);
    }
  }, []);

  const [stages, setStages] = useState([createEmptyStage()]);
  const [translationSuggestions, setTranslationSuggestions] = useState({});
  const [searchModel, setSearchModel] = useState(DEFAULT_SEARCH_MODEL);
  const [stageFocusRequest, setStageFocusRequest] = useState(null);

  const [searchResults, setSearchResults] = useState([]);
  const [dropSimilarMode, setDropSimilarMode] = useState(false);
  const [droppedFrameNames, setDroppedFrameNames] = useState(() => new Set());
  const [dropPreview, setDropPreview] = useState(null);
  const [dropConfirming, setDropConfirming] = useState(false);
  const dropPreviewRequestRef = useRef(0);
  const [lastFinalQueries, setLastFinalQueries] = useState([]);
  const [resultIsAmbiguous, setResultIsAmbiguous] = useState(false);
  const [teamworkFrames, setTeamworkFrames] = useState([]);
  const [trakeFrames, setTrakeFrames] = useState([]);
  const [trakePreviewShot, setTrakePreviewShot] = useState(null);
  const [wrongFrames, setWrongFrames] = useState([]);
  const [loading, setLoading] = useState(false);
  const [timingInfo, setTimingInfo] = useState(null);
  const [correctSubmission, setCorrectSubmission] = useState(null);

  const [audioVolume, setAudioVolume] = useState(() => parseFloat(localStorage.getItem('opencubee_volume') || '1'));
  const [audioDuration, setAudioDuration] = useState(() => parseInt(localStorage.getItem('opencubee_duration') || '0'));
  const [audioList, setAudioList] = useState([]);
  const [currentAudioIndex, setCurrentAudioIndex] = useState(0);
  const [selectedPartitions, setSelectedPartitions] = useState([]);
  const [partitionMode, setPartitionMode] = useState('include');

  const audioVolumeRef = useRef(audioVolume);
  const audioDurationRef = useRef(audioDuration);
  const audioListRef = useRef(audioList);

  const playingAudioRef = useRef(null);
  const phonkIndexRef = useRef(0);

  const handleNextAudio = useCallback(() => {
    if (audioList.length === 0) return;
    const nextIdx = (currentAudioIndex + 1) % audioList.length;
    phonkIndexRef.current = nextIdx;
    setCurrentAudioIndex(nextIdx);
  }, [audioList.length, currentAudioIndex]);

  const handlePrevAudio = useCallback(() => {
    if (audioList.length === 0) return;
    const prevIdx = (currentAudioIndex - 1 + audioList.length) % audioList.length;
    phonkIndexRef.current = prevIdx;
    setCurrentAudioIndex(prevIdx);
  }, [audioList.length, currentAudioIndex]);

  useEffect(() => {
    getAudioList().then(res => {
      if (res?.tracks) {
        setAudioList(res.tracks);
        audioListRef.current = res.tracks;
      }
    }).catch(console.warn);
  }, []);

  const handleUploadAudio = async (files) => {
    try {
      await uploadAudioFiles(Array.from(files));
      const res = await getAudioList();
      if (res?.tracks) {
        setAudioList(res.tracks);
        audioListRef.current = res.tracks;
        toast.success('Audio uploaded!');
      }
    } catch (err) {
      toast.error('Failed to upload audio');
    }
  };

  const handleStopAudio = useCallback(() => {
    if (playingAudioRef.current) {
      playingAudioRef.current.pause();
    }
    socketRef.current?.send?.(JSON.stringify({ type: 'global_audio_stop', data: {} }));
  }, []);

  useEffect(() => {
    audioVolumeRef.current = audioVolume;
    localStorage.setItem('opencubee_volume', audioVolume.toString());
    if (playingAudioRef.current) {
      playingAudioRef.current.volume = audioVolume;
    }
  }, [audioVolume]);

  useEffect(() => {
    audioDurationRef.current = audioDuration;
    localStorage.setItem('opencubee_duration', audioDuration.toString());
  }, [audioDuration]);

  const [translationMode, setTranslationMode] = useState(() => {
    const savedMode = localStorage.getItem('opencubee_translation_mode');
    if (TRANSLATION_MODES.has(savedMode)) return savedMode;
    const savedAutoTranslate = localStorage.getItem('opencubee_auto_translate');
    return savedAutoTranslate === 'false' ? 'off' : 'llm';
  });
  const autoTranslate = translationMode === 'llm';

  useEffect(() => {
    localStorage.setItem('opencubee_translation_mode', translationMode);
    localStorage.setItem('opencubee_auto_translate', autoTranslate);
  }, [translationMode, autoTranslate]);

  const [page, setPage] = useState(1);
  const [hasMore, setHasMore] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [goBackDepth, setGoBackDepth] = useState(0);
  const [goForwardDepth, setGoForwardDepth] = useState(0);

  const [lockedVideos, setLockedVideos] = useState([]);
  const [excludedVideos, setExcludedVideos] = useState([]);
  const [timeRanges, setTimeRanges] = useState([]);
  const [timeRangeDraft, setTimeRangeDraft] = useState('');
  const [showTimeRanges, setShowTimeRanges] = useState(false);
  const [timeRangeError, setTimeRangeError] = useState('');
  const [fpsMapping, setFpsMapping] = useState({});
  useEffect(() => {
    let cancelled = false;
    fetch(`${BASE_URL}/search_fps`).then(response => {
      if (!response.ok) throw new Error('Could not load video FPS for time filtering.');
      return response.json();
    }).then(mapping => { if (!cancelled) setFpsMapping(mapping); })
      .catch(error => { if (!cancelled) toast.error(error.message); });
    return () => { cancelled = true; };
  }, []);
  const scopeRef = useRef({});
  scopeRef.current = { lockedVideos, excludedVideos, timeRanges };

  const searchScope = useMemo(() => ({
    video_ids: lockedVideos.map(v => v.videoId),
    excluded_video_ids: excludedVideos.map(v => v.videoId),
    time_ranges: timeRanges,
  }), [lockedVideos, excludedVideos, timeRanges]);
  const lockedVideoIdList = useMemo(() => lockedVideos.map(v => v.videoId), [lockedVideos]);

  // DRES Submit Mode (KIS, QA, Trake)
  const [dresSessionId, setDresSessionId] = useState(() => sessionStorage.getItem('dresSessionId') || null);
  const [dresEvaluationId, setDresEvaluationId] = useState(() => sessionStorage.getItem('dresEvaluationId') || null);
  const [dresUsername, setDresUsername] = useState(() => sessionStorage.getItem('dresUsername') || null);
  const [dresMode, setDresMode] = useState('KIS');
  const isHoveringTrakePanelRef = useRef(false);
  const setIsHoveringTrakePanel = useCallback((val) => {
    isHoveringTrakePanelRef.current = val;
  }, []);
  const hoveredFrameRef = useRef(null);
  const setHoveredFrame = useCallback((frame) => {
    hoveredFrameRef.current = frame;
  }, []);
  const [openDresSubmit, setOpenDresSubmit] = useState(null);

  useEffect(() => {
    if (dresMode !== 'QA') {
      setOpenDresSubmit(null);
    }
  }, [dresMode]);

  const socketRef = useRef(null);
  const [realtimeStatus, setRealtimeStatus] = useState('disconnected');
  const lastRealtimeWarningRef = useRef(0);
  const latestWorkspaceRef = useRef(null);
  const submittedStagesRef = useRef(null);
  const submittedSearchModelRef = useRef(DEFAULT_SEARCH_MODEL);
  const previousTranslationModeRef = useRef(translationMode);
  const lastFocusedStageIndexRef = useRef(null);
  const searchFocusBlockedRef = useRef(false);
  searchFocusBlockedRef.current = Boolean(
    showUserModal || activeModal || previewVideoData || zoomedImage || contextShot || openDresSubmit
  );

  useEffect(() => {
    const handleFocusIn = (event) => {
      const stageNode = event.target?.closest?.('[data-stage-index]');
      if (stageNode && stageNode.dataset.stageIndex !== undefined) {
        const idx = parseInt(stageNode.dataset.stageIndex, 10);
        if (!isNaN(idx)) {
          lastFocusedStageIndexRef.current = idx;
        }
      }
    };
    document.addEventListener('focusin', handleFocusIn);
    return () => document.removeEventListener('focusin', handleFocusIn);
  }, []);
  latestWorkspaceRef.current = {
    stages,
    searchModel,
    translationMode,
    autoTranslate,
    searchResults,
    lastFinalQueries,
    resultIsAmbiguous,
    isClustered,
    isAmbiguous,
    timingInfo,
    page,
    hasMore,
    contextShot,
  };

  const sendRealtimeMessage = useCallback((message, { notify = true } = {}) => {
    const socket = socketRef.current;
    if (socket?.readyState === WebSocket.OPEN) {
      try {
        socket.send(JSON.stringify(message));
        return true;
      } catch (error) {
        console.error('[ws] failed to send message:', error);
      }
    }
    if (notify && Date.now() - lastRealtimeWarningRef.current > 3000) {
      lastRealtimeWarningRef.current = Date.now();
      toast.error('Teamwork is reconnecting. Please try again in a moment.');
    }
    return false;
  }, []);

  const updateHistoryDepths = (store = readWorkspaceHistory()) => {
    const currentIndex = store.entries.findIndex((entry) => entry.id === store.currentId);
    setGoBackDepth(currentIndex > 0 ? Math.min(currentIndex, MAX_GO_BACK_STEPS - 1) : 0);
    setGoForwardDepth(currentIndex >= 0 ? store.entries.length - currentIndex - 1 : 0);
  };

  const restoreWorkspaceSnapshot = (snapshot) => {
    const restoredStages = snapshot.stages || [createEmptyStage()];
    const stagesWithDefaultOcr = restoredStages.map((stage) => {
      const legacyRegion = snapshot.spatialShortcutRegion && snapshot.spatialShortcutRegion !== 'full'
        ? snapshot.spatialShortcutRegion : null;
      const spatialRegion = stage.spatialRegion || stage.spatial_region || legacyRegion || 'auto';
      return {
        ...stage,
        ocrActive: true,
        asrActive: true,
        spatialRegion,
        spatialOnly: stage.spatialOnly === true || Boolean(legacyRegion),
      };
    });
    setStages(stagesWithDefaultOcr);
    submittedStagesRef.current = snapshot.submittedStages || snapshot.stages || null;
    setSearchModel(normalizeSearchModel(snapshot.searchModel, DEFAULT_SEARCH_MODEL));
    const restoredTranslationMode = TRANSLATION_MODES.has(snapshot.translationMode)
      ? snapshot.translationMode
      : (snapshot.autoTranslate === false ? 'off' : 'llm');
    setTranslationMode(restoredTranslationMode);
    previousTranslationModeRef.current = restoredTranslationMode;
    submittedSearchModelRef.current = normalizeSearchModel(snapshot.submittedSearchModel || snapshot.searchModel, DEFAULT_SEARCH_MODEL);
    setSearchResults(snapshot.searchResults || []);
    setLastFinalQueries(snapshot.lastFinalQueries || []);
    setResultIsAmbiguous(snapshot.resultIsAmbiguous || false);
    setIsClustered(snapshot.isClustered || false);
    setIsAmbiguous(snapshot.isAmbiguous ?? true);
    setTimingInfo(snapshot.timingInfo || null);
    setPage(snapshot.page || 1);
    setHasMore(snapshot.hasMore || false);
    setContextShot(snapshot.contextShot || null);
    setLoading(false);
    setLoadingMore(false);
  };

  useEffect(() => {
    if (previousTranslationModeRef.current === translationMode) return;
    previousTranslationModeRef.current = translationMode;
    submittedStagesRef.current = null;
    setTranslationSuggestions({});
    setLastFinalQueries([]);
    setPage(1);
    setHasMore(false);
  }, [translationMode]);

  const saveWorkspaceHistoryEntry = (overrides = {}, { replace = false } = {}) => {
    if (!latestWorkspaceRef.current) return;

    const snapshot = cloneState({ ...latestWorkspaceRef.current, ...overrides });
    const currentBrowserId = window.history.state?.[WORKSPACE_HISTORY_STATE_KEY] || null;
    const store = readWorkspaceHistory();
    const activeId = store.currentId || currentBrowserId;
    let entries = store.entries;

    if (!replace) {
      const currentIndex = entries.findIndex((entry) => entry.id === activeId);
      if (currentIndex >= 0) entries = entries.slice(0, currentIndex + 1);
    }

    const id = replace && activeId ? activeId : createHistoryId();
    const nextEntry = { id, snapshot };
    const existingIndex = entries.findIndex((entry) => entry.id === id);
    if (existingIndex >= 0) {
      entries = entries.map((entry) => (entry.id === id ? nextEntry : entry));
    } else {
      entries = [...entries, nextEntry];
    }

    if (entries.length > MAX_GO_BACK_STEPS) {
      entries = entries.slice(-MAX_GO_BACK_STEPS);
    }

    const nextStore = { entries, currentId: id };
    writeWorkspaceHistory(nextStore);
    const historyState = { ...(window.history.state || {}), [WORKSPACE_HISTORY_STATE_KEY]: id };
    if (replace) {
      window.history.replaceState(historyState, '', window.location.href);
    } else {
      window.history.pushState(historyState, '', window.location.href);
    }
    updateHistoryDepths(nextStore);
  };

  const goBackOneStep = () => {
    if (goBackDepth <= 0) {
      toast('No previous browser step to restore.');
      return;
    }
    window.history.back();
  };

  const goForwardOneStep = () => {
    if (goForwardDepth <= 0) {
      toast('No forward browser step to restore.');
      return;
    }
    window.history.forward();
  };

  const getWorkspaceHistoryEntries = () => {
    return readWorkspaceHistory().entries;
  };

  const handleClearHistory = () => {
    writeWorkspaceHistory({ entries: [], currentId: null });
    updateHistoryDepths({ entries: [], currentId: null });
    toast.success('Search history cleared.');
  };

  const handleRestoreHistoryId = (historyId) => {
    const store = readWorkspaceHistory();
    const entry = store.entries.find((item) => item.id === historyId);
    if (!entry) {
      toast.error('History entry not found');
      return;
    }
    const updatedStore = { ...store, currentId: historyId };
    writeWorkspaceHistory(updatedStore);
    restoreWorkspaceSnapshot(entry.snapshot);
    updateHistoryDepths(updatedStore);
    const historyState = { ...(window.history.state || {}), [WORKSPACE_HISTORY_STATE_KEY]: historyId };
    window.history.pushState(historyState, '', window.location.href);
    toast.success('Restored previous search state.');
  };

  const setStagesWithHistory = useCallback((updater) => {
    setStages(updater);
  }, []);

  const setIsClusteredWithHistory = useCallback((value) => {
    setIsClustered(value);
  }, []);

  const setIsAmbiguousWithHistory = useCallback((value) => {
    setIsAmbiguous(value);
  }, []);



  const toggleVideoLock = useCallback((shot) => {
    const videoId = shot.video_id || extractVideoId(shot.frame_name);
    if (!videoId) return;
    setExcludedVideos(prev => prev.filter(v => v.videoId !== videoId));
    setLockedVideos(prev => {
      const exists = prev.some(v => v.videoId === videoId);
      if (exists) return prev.filter(v => v.videoId !== videoId);
      return [...prev, {
        videoId,
        frameName: shot.frame_name,
        thumbnailUrl: shot.url || getImageUrl(shot.frame_name),
      }];
    });
  }, []);

  const toggleVideoExclusion = useCallback((shot) => {
    const videoId = shot.video_id || extractVideoId(shot.frame_name);
    if (!videoId) return;
    setLockedVideos(prev => prev.filter(v => v.videoId !== videoId));
    setExcludedVideos(prev => prev.some(v => v.videoId === videoId)
      ? prev.filter(v => v.videoId !== videoId)
      : [...prev, { videoId, frameName: shot.frame_name, thumbnailUrl: shot.url || getImageUrl(shot.frame_name) }]);
  }, []);

  const filterByLockedVideos = useCallback((results) => {
    const scope = scopeRef.current;
    const excluded = new Set(scope.excludedVideos.map(v => v.videoId));
    const visit = (result) => {
      const videoId = result.video_id || extractVideoId(result.frame_name);
      if (result.frame_name && droppedFrameNames.has(result.frame_name)) return null;
      if (excluded.has(videoId)) return null;
      const next = { ...result };
      for (const key of ['shots', 'clusters']) {
        if (!Array.isArray(next[key])) continue;
        next[key] = next[key].map(visit).filter(Boolean);
        if (!next[key].length) return null;
      }
      if (!next.shots && !next.clusters && scope.timeRanges.length) {
        const seconds = next.time_seconds ?? (fpsMapping[videoId] ? getDresFrameNumber(next) / fpsMapping[videoId] : NaN);
        if (!Number.isFinite(seconds) || !scope.timeRanges.some(r => r.start <= seconds && seconds <= r.end)) return null;
      }
      if (next.best_shot && next.shots?.length) next.best_shot = next.shots[0];
      return next;
    };
    return results.map(visit).filter(Boolean);
  }, [droppedFrameNames, fpsMapping]);

  const visibleSearchResults = useMemo(() => filterByLockedVideos(searchResults),
    [searchResults, lockedVideos, excludedVideos, timeRanges, filterByLockedVideos]);

  const handleDropSimilarFrames = useCallback(async (shot) => {
    const sourceFrameName = shot?.frame_name;
    if (!sourceFrameName) {
      toast.error('This frame has no keyframe name to compare.');
      return;
    }

    const requestId = ++dropPreviewRequestRef.current;
    const models = normalizeSearchModel(
      submittedSearchModelRef.current || searchModel,
      DEFAULT_SEARCH_MODEL,
    );
    toast.loading('Finding similar frames…', { id: 'drop-similar-frames' });
    try {
      const preview = await previewDropSimilarFrames(sourceFrameName, 0.90, models);
      if (requestId !== dropPreviewRequestRef.current) return;
      setDropPreview(preview);
      toast.dismiss('drop-similar-frames');
    } catch (error) {
      if (requestId === dropPreviewRequestRef.current) {
        toast.error(`Could not preview similar frames: ${error.message}`, { id: 'drop-similar-frames' });
      }
    }
  }, [searchModel]);

  const cancelDropPreview = useCallback(() => {
    dropPreviewRequestRef.current += 1;
    setDropPreview(null);
  }, []);

  const confirmDropPreview = useCallback(async () => {
    if (!dropPreview || dropConfirming) return;
    setDropConfirming(true);
    try {
      const response = await dropSimilarFrames(
        dropPreview.source_frame_name,
        dropPreview.matches.map((match) => match.frame_name),
        username,
        dropPreview.threshold,
        dropPreview.models,
      );
      const names = new Set((response.dropped_frames || []).map((match) => match.frame_name).filter(Boolean));
      setDroppedFrameNames((previous) => new Set([...previous, ...names]));
      setDropPreview(null);
      toast.success(`Dropped ${response.newly_dropped_count ?? names.size} shared frames.`);
    } catch (error) {
      toast.error(`Could not drop frames: ${error.message}`);
      if (error.message.includes('Preview the group again')) setDropPreview(null);
    } finally {
      setDropConfirming(false);
    }
  }, [dropPreview, dropConfirming, username]);

  useEffect(() => {
    const timer = setTimeout(() => {
      try {
        const ranges = timeRangeDraft.trim() ? timeRangeDraft.split(';').map(part => {
          const match = part.trim().match(/^(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)$/);
          if (!match) throw new Error('Use seconds: 0-16; 32-35');
          const start = Number(match[1]), end = Number(match[2]);
          if (!Number.isFinite(start) || !Number.isFinite(end) || end < start) throw new Error('Each range must have start ≤ end.');
          return { start, end };
        }) : [];
        if (JSON.stringify(ranges) !== JSON.stringify(scopeRef.current.timeRanges)) {
          setTimeRanges(ranges);
          scopeRef.current = { ...scopeRef.current, timeRanges: ranges };
        }
        setTimeRangeError('');
      } catch (error) {
        setTimeRangeError(error.message);
      }
    }, 300);
    return () => clearTimeout(timer);
  }, [timeRangeDraft]);

  const enhanceStagesForSearch = async (inputStages, currentSearchModel = []) => {
    const nextSuggestions = {};
    const enhancedStages = await Promise.all(inputStages.map(async (stage) => {
      const isEnhance = !!stage.options?.enhance;

      if (!isEnhance && translationMode === 'off') {
        return stage;
      }

      const sourceQuery = stage.queryType === 'image'
        ? (stage.imageText || '').trim()
        : (stage.queryText || '').trim();
      if (!sourceQuery) return stage;

      try {
        const response = await enhanceQuery({
          query: sourceQuery,
          ocr_query: stage.ocrActive ? stage.ocrText || null : null,
          asr_query: stage.asrActive ? stage.asrText || null : null,
          literal_translate: !isEnhance,
          ...(!isEnhance ? {
            translation_provider: translationMode === 'gg' ? 'pad' : 'llm',
          } : {}),
        });

        if (response.translation_error) {
          const providerLabel = translationMode === 'gg' ? 'ggTrans' : 'Auto Translate';
          toast.error(`${providerLabel} failed; searching with the original query.`, {
            id: 'translation-fallback',
          });
        }
        if (!isEnhance && translationMode === 'gg' && response.suggested_query) {
          nextSuggestions[stage.id] = {
            sourceQuery,
            text: response.suggested_query,
          };
        }
        const enhanced = response.enhanced_query?.trim();
        if (!enhanced) return stage;

        return stage.queryType === 'image'
          ? { ...stage, imageText: enhanced }
          : { ...stage, queryText: enhanced };
      } catch (err) {
        console.error("Translation/Enhance failed:", err);
        return stage;
      }
    }));

    setTranslationSuggestions(translationMode === 'gg' ? nextSuggestions : {});
    return enhancedStages;
  };

  useEffect(() => {
    localStorage.setItem('videoSearchTheme', theme);
  }, [theme]);

  useEffect(() => {
    if (theme !== 'random') return undefined;

    const pickNextTheme = () => {
      setRandomTheme((current) => {
        const choices = RANDOM_THEME_OPTIONS.filter((item) => item !== current);
        return choices[Math.floor(Math.random() * choices.length)] || current;
      });
    };

    pickNextTheme();
    const intervalId = window.setInterval(pickNextTheme, 10000);
    return () => window.clearInterval(intervalId);
  }, [theme]);

  useEffect(() => {
    // History from before ambiguous mode became the default stored `false`.
    // Migrate it once so an old browser session cannot override the new default.
    if (sessionStorage.getItem(AMBIGUOUS_DEFAULT_MIGRATION_KEY) !== 'done') {
      const existingStore = readWorkspaceHistory();
      writeWorkspaceHistory({
        ...existingStore,
        entries: existingStore.entries.map((entry) => ({
          ...entry,
          snapshot: { ...entry.snapshot, isAmbiguous: true },
        })),
      });
      sessionStorage.setItem(AMBIGUOUS_DEFAULT_MIGRATION_KEY, 'done');
    }

    const currentId = window.history.state?.[WORKSPACE_HISTORY_STATE_KEY] || null;
    const store = readWorkspaceHistory();
    const currentEntry = store.entries.find((entry) => entry.id === currentId);

    if (currentEntry) {
      const nextStore = { ...store, currentId };
      writeWorkspaceHistory(nextStore);
      restoreWorkspaceSnapshot(currentEntry.snapshot);
      updateHistoryDepths(nextStore);
    } else {
      saveWorkspaceHistoryEntry({}, { replace: true });
    }

    const handlePopState = (event) => {
      const historyId = event.state?.[WORKSPACE_HISTORY_STATE_KEY];
      if (!historyId) return;

      const nextStore = readWorkspaceHistory();
      const entry = nextStore.entries.find((item) => item.id === historyId);
      if (!entry) {
        toast('That browser history step is no longer stored.');
        updateHistoryDepths(nextStore);
        return;
      }

      const updatedStore = { ...nextStore, currentId: historyId };
      writeWorkspaceHistory(updatedStore);
      restoreWorkspaceSnapshot(entry.snapshot);
      updateHistoryDepths(updatedStore);
    };

    window.addEventListener('popstate', handlePopState);
    return () => window.removeEventListener('popstate', handlePopState);
  }, []);

  useEffect(() => {
    if (!zoomedImage) return;

    const handleKeyDown = (event) => {
      if (event.key === 'Escape') setZoomedImage(null);
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [zoomedImage]);

  useEffect(() => {
    const updateLatestStage = (updater) => {
      setStagesWithHistory((prev) => {
        if (prev.length === 0) return [createEmptyStage()];
        const next = [...prev];
        next[next.length - 1] = updater(next[next.length - 1]);
        return next;
      });
    };

    const focusLatestStageField = (field) => {
      const latestStage = latestWorkspaceRef.current?.stages?.at(-1);
      if (!latestStage) return;
      setStageFocusRequest({ stageId: latestStage.id, field, token: Date.now() });
    };

    const insertCharacterIntoInput = (inputEl, char) => {
      if (!inputEl) return;
      const start = typeof inputEl.selectionStart === 'number' ? inputEl.selectionStart : inputEl.value.length;
      const end = typeof inputEl.selectionEnd === 'number' ? inputEl.selectionEnd : inputEl.value.length;
      const val = inputEl.value || '';
      const newVal = val.slice(0, start) + char + val.slice(end);

      const prototype = inputEl.tagName === 'TEXTAREA'
        ? window.HTMLTextAreaElement.prototype
        : window.HTMLInputElement.prototype;
      const valueSetter = Object.getOwnPropertyDescriptor(prototype, 'value')?.set;

      if (valueSetter) {
        valueSetter.call(inputEl, newVal);
      } else {
        inputEl.value = newVal;
      }

      inputEl.selectionStart = inputEl.selectionEnd = start + char.length;
      inputEl.dispatchEvent(new Event('input', { bubbles: true }));
    };

    const handleKeyDown = (event) => {
      const isInputOrEditable = (target) => {
        if (!target) return false;
        const tagName = target.tagName?.toUpperCase();
        if (tagName === 'INPUT' || tagName === 'TEXTAREA' || tagName === 'SELECT') return true;
        if (target.isContentEditable) return true;
        return Boolean(target.closest?.('input, textarea, select, [contenteditable="true"]'));
      };

      const isModalActive = searchFocusBlockedRef.current || Boolean(
        document.querySelector('[role="dialog"], [data-shortcut-scope="modal"]')
      );
      const isModifierPressed = event.ctrlKey || event.altKey || event.metaKey;
      const isPlainLeft = event.key === 'ArrowLeft' && !event.shiftKey;
      const isLetter = event.key?.length === 1 && /\p{L}/u.test(event.key);

      if (!event.defaultPrevented && !event.isComposing && !isModifierPressed
        && (isPlainLeft || isLetter) && !isInputOrEditable(document.activeElement) && !isModalActive) {
        const stageIdx = lastFocusedStageIndexRef.current;
        const selector = '[data-field="query"]:not([disabled]), [data-field="imageText"]:not([disabled])';
        const panel = document.getElementById('left-search-panel');
        const stage = stageIdx != null ? panel?.querySelector(`[data-stage-index="${stageIdx}"]`) : null;
        const searchInput = stage?.querySelector(selector) || panel?.querySelector(selector);
        if (searchInput) {
          event.preventDefault();
          setIsMobileMenuOpen(true);
          searchInput.focus();
          const end = searchInput.value.length;
          searchInput.setSelectionRange?.(end, end);
          if (isLetter) insertCharacterIntoInput(searchInput, event.key);
          return;
        }
      }

      if (event.ctrlKey && !event.altKey && !event.metaKey && !event.shiftKey && event.code === 'KeyQ') {
        event.preventDefault();
        setIsSemanticAsr((prev) => {
          const next = !prev;
          toast.success(next ? 'Semantic ASR Mode: ON' : 'Semantic ASR Mode: OFF');
          return next;
        });
        return;
      }

      if (event.ctrlKey && !event.altKey && !event.metaKey && !event.shiftKey) {
        const key = event.key.toLowerCase();
        if (key === 'e') {
          event.preventDefault();
          updateLatestStage((stage) => ({
            ...stage,
            options: {
              ...(stage.options || {}),
              enhance: !stage.options?.enhance,
            },
          }));
        }
        return;
      }

      if (!event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;

      if (event.code === 'Digit5' || event.code === 'Numpad5') {
        event.preventDefault();
        setShowTimeRanges(prev => !prev);
        return;
      }
      if (event.code === 'Digit6' || event.code === 'Numpad6') {
        event.preventDefault();
        if (!event.repeat && hoveredFrameRef.current) toggleVideoExclusion(hoveredFrameRef.current);
        return;
      }

      const spatialShortcut = SPATIAL_SHORTCUTS[event.code];
      if (spatialShortcut) {
        event.preventDefault();
        const focusedStage = document.activeElement?.closest('[data-stage-index]');
        const focusedIndex = focusedStage ? Number.parseInt(focusedStage.dataset.stageIndex, 10) : -1;
        const targetIndex = Number.isInteger(focusedIndex) && focusedIndex >= 0
          ? focusedIndex
          : (latestWorkspaceRef.current?.stages?.length || 1) - 1;
        setStagesWithHistory((prev) => prev.map((stage, index) => {
          if (index !== targetIndex) return stage;
          const current = getStageSpatialRegion(stage);
          const nextRegion = current === spatialShortcut.region ? 'auto' : spatialShortcut.region;
          return { ...stage, spatialRegion: nextRegion, spatialOnly: nextRegion !== 'auto' };
        }));
        const currentTarget = latestWorkspaceRef.current?.stages?.[targetIndex];
        const isTurningOff = getStageSpatialRegion(currentTarget) === spatialShortcut.region;
        toast.success(isTurningOff
          ? `Spatial search OFF for box ${targetIndex + 1}`
          : `${spatialShortcut.label} spatial search for box ${targetIndex + 1}`,
          { position: 'top-right' });
        return;
      }

      const key = event.key.toLowerCase();
      if (key === 'l') {
        event.preventDefault();
        setShowAgentPanel((prev) => !prev);
      } else if (key === 'q') {
        event.preventDefault();
        setDresMode((previousMode) => {
          const nextMode = previousMode === 'QA' ? 'KIS' : 'QA';
          toast.success(`DRES ${nextMode} Mode: ON`);
          return nextMode;
        });
      } else if (key === 'arrowleft' || key === 'backspace') {
        event.preventDefault();
        const store = readWorkspaceHistory();
        const currentIndex = store.entries.findIndex((entry) => entry.id === store.currentId);
        if (currentIndex > 0) {
          window.history.back();
        } else {
          toast('No previous browser step to restore.');
        }
      } else if (key === 'arrowright') {
        event.preventDefault();
        const store = readWorkspaceHistory();
        const currentIndex = store.entries.findIndex((entry) => entry.id === store.currentId);
        if (currentIndex >= 0 && currentIndex < store.entries.length - 1) {
          window.history.forward();
        } else {
          toast('No forward browser step to restore.');
        }
      } else if (key === 't') {
        event.preventDefault();
        focusLatestStageField('ocr');
      } else if (key === 'y') {
        event.preventDefault();
        focusLatestStageField('asr');
      } else if (key === 'i') {
        event.preventDefault();
        const latestStage = latestWorkspaceRef.current?.stages?.at(-1);
        const nextField = latestStage?.queryType === 'image' ? 'query' : 'imageText';
        updateLatestStage((stage) => ({ ...stage, queryType: stage.queryType === 'image' ? 'text' : 'image' }));
        focusLatestStageField(nextField);
      } else if (event.key === '+' || event.key === '=') {
        event.preventDefault();
        const activeStage = document.activeElement?.closest('[data-stage-index]');
        const targetIndex = activeStage ? parseInt(activeStage.dataset.stageIndex, 10) : -1;
        const nextStage = createEmptyStage();
        setStagesWithHistory((prev) => {
          const idx = (targetIndex >= 0 && targetIndex < prev.length) ? targetIndex : 0;
          const next = [...prev];
          next.splice(idx, 0, nextStage);
          return next;
        });
        setStageFocusRequest({ stageId: nextStage.id, field: 'query', token: Date.now() });
      } else if (event.key === '-') {
        event.preventDefault();
        const activeStage = document.activeElement?.closest('[data-stage-index]');
        const targetIndex = activeStage ? parseInt(activeStage.dataset.stageIndex, 10) : -1;
        setStagesWithHistory((prev) => {
          if (prev.length <= 1) return prev;
          let idx = 0;
          if (targetIndex > 0) idx = targetIndex - 1;
          const next = [...prev];
          next.splice(idx, 1);
          return next;
        });
      } else if (event.key === ']') {
        event.preventDefault();
        const activeStage = document.activeElement?.closest('[data-stage-index]');
        const targetIndex = activeStage ? parseInt(activeStage.dataset.stageIndex, 10) : -1;
        const nextStage = createEmptyStage();
        setStagesWithHistory((prev) => {
          const idx = (targetIndex >= 0 && targetIndex < prev.length) ? targetIndex + 1 : prev.length;
          const next = [...prev];
          next.splice(idx, 0, nextStage);
          return next;
        });
        setStageFocusRequest({ stageId: nextStage.id, field: 'query', token: Date.now() });
      } else if (event.key === '[') {
        event.preventDefault();
        const activeStage = document.activeElement?.closest('[data-stage-index]');
        const targetIndex = activeStage ? parseInt(activeStage.dataset.stageIndex, 10) : -1;
        setStagesWithHistory((prev) => {
          if (prev.length <= 1) return prev;
          let idx = prev.length - 1;
          if (targetIndex >= 0 && targetIndex < prev.length - 1) idx = targetIndex + 1;
          const next = [...prev];
          next.splice(idx, 1);
          return next;
        });
      } else if (key === 'r') {
        event.preventDefault();
        executeResetRef.current();
      } else if (key === 'x') {
        event.preventDefault();
        setPartitionMode((prev) => prev === 'include' ? 'exclude' : 'include');
        toast.success('Partition Mode Toggled');
      } else if (key === 'a') {
        event.preventDefault();
        setTranslationMode((prev) => (prev === 'llm' ? 'gg' : prev === 'gg' ? 'off' : 'llm'));
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  useEffect(() => {
    if (!username) {
      return undefined;
    }

    const wsUrl = getWsUrl();
    let disposed = false;
    let currentSocket = null;
    let reconnectTimer = null;
    let heartbeatTimer = null;
    let reconnectAttempt = 0;
    let lastPongAt = 0;

    const clearHeartbeat = () => {
      if (heartbeatTimer) window.clearInterval(heartbeatTimer);
      heartbeatTimer = null;
    };

    const scheduleReconnect = () => {
      if (disposed || reconnectTimer) return;
      const delay = Math.min(1000 * (2 ** reconnectAttempt), 10000);
      reconnectAttempt += 1;
      setRealtimeStatus('reconnecting');
      reconnectTimer = window.setTimeout(() => {
        reconnectTimer = null;
        connect();
      }, delay);
    };

    const handleMessage = (event) => {
      let message;
      try {
        message = JSON.parse(event.data);
      } catch (error) {
        console.error('[ws] invalid JSON message:', error);
        return;
      }
      const { type, data } = message;

      if (type === 'pong') {
        lastPongAt = Date.now();
        return;
      }
      if (type === 'error') {
        console.error('[ws] server rejected a message:', data?.detail || data);
        toast.error(data?.detail || 'Teamwork message was rejected.');
        return;
      }

      if (type === 'new_frame') {
        if (!data?.shot) return;
        const mappedData = {
          ...data,
          shot: {
            ...data.shot,
            url: data.shot.url?.startsWith('data:image')
              ? data.shot.url
              : (getImageUrl(data.shot.url || data.shot.frame_name) || data.shot.url)
          }
        };
        setTeamworkFrames((prev) => {
          const incomingKey = getShotKey(mappedData.shot);
          if (incomingKey && prev.some((frame) => getShotKey(frame.shot) === incomingKey)) return prev;
          return [mappedData, ...prev];
        });
      } else if (type === 'remove_frame') {
        setTeamworkFrames((prev) => prev.filter((f) => {
          const shot = f.shot || {};
          return !(
            (data.filepath && shot.filepath === data.filepath) ||
            (data.frame_name && shot.frame_name === data.frame_name) ||
            (data.url && shot.url === data.url)
          );
        }));
      } else if (type === 'clear_panel') {
        setTeamworkFrames([]);
      } else if (type === 'team_sync') {
        const mappedData = (data || []).map((frame) => ({
          ...frame,
          shot: {
            ...(frame.shot || {}),
            url: frame.shot?.url?.startsWith('data:image')
              ? frame.shot.url
              : (getImageUrl(frame.shot?.url || frame.shot?.frame_name) || frame.shot?.url),
          },
        })).filter((frame) => frame.shot && getShotKey(frame.shot));
        setTeamworkFrames(mappedData);
      } else if (type === 'multiagent_loop_progress') {
        window.dispatchEvent(new CustomEvent('multiagent_loop_progress', { detail: data }));
      } else if (type === 'global_wrong_submission') {
        if (!data?.shot) return;
        setWrongFrames((prev) => {
          const incomingKey = getShotKey(data.shot);
          if (incomingKey && prev.some((frame) => getShotKey(frame) === incomingKey)) return prev;
          return [data.shot, ...prev];
        });

        try {
          if (playingAudioRef.current) {
            playingAudioRef.current.pause();
          }
          const audio = new Audio('/wrong.mp3');
          audio.volume = audioVolumeRef.current;
          playingAudioRef.current = audio;
          audio.play().catch(e => console.log("Audio play failed:", e));

          setTimeout(() => {
            if (playingAudioRef.current === audio) {
              audio.pause();
            }
          }, (audioDurationRef.current > 0 ? (audioDurationRef.current * 1000) : 5000));
        } catch (e) { }

      } else if (type === 'wrong_frames_sync') {
        const mappedData = (data || []).map(shot => ({
          ...shot,
          url: getImageUrl(shot.url || shot.frame_name)
        }));
        setWrongFrames(mappedData);
      } else if (type === 'trake_sync') {
        const mappedData = (data || []).map(shot => ({
          ...shot,
          url: getImageUrl(shot.url || shot.frame_name)
        }));
        setTrakeFrames(mappedData);
      } else if (type === 'trake_add') {
        const mappedShot = {
          ...data.shot,
          url: data.shot.url?.startsWith('data:image')
            ? data.shot.url
            : (getImageUrl(data.shot.url || data.shot.frame_name) || data.shot.url)
        };
        setTrakeFrames(prev => {
          const incomingKey = getShotKey(mappedShot);
          if (incomingKey && prev.some(s => getShotKey(s) === incomingKey)) return prev;
          return [...prev, mappedShot];
        });
      } else if (type === 'trake_remove') {
        const frameKey = data.frame_key || data.filepath;
        setTrakeFrames(prev => prev.filter(s => getShotKey(s) !== frameKey));
      } else if (type === 'global_correct_submission') {
        const mappedShot = {
          ...data.shot,
          url: data.shot.url?.startsWith('data:image')
            ? data.shot.url
            : (getImageUrl(data.shot.url || data.shot.frame_name) || data.shot.url)
        };
        setCorrectSubmission(mappedShot);
        setWrongFrames([]);
        setTeamworkFrames([{ shot: mappedShot, user: data.user || { name: 'SYSTEM', color: '#10b981' } }]);

        try {
          if (playingAudioRef.current) {
            playingAudioRef.current.pause();
          }
          let urlToPlay = data.trackUrl;
          if (!urlToPlay) {
            const list = audioListRef.current;
            if (list && list.length > 0) {
              const currentIndex = phonkIndexRef.current % list.length;
              phonkIndexRef.current = currentIndex + 1;
              setCurrentAudioIndex(currentIndex + 1);
              urlToPlay = getAudioFileUrl(list[currentIndex]);
            } else {
              urlToPlay = '/phonk1.MP3';
            }
          }

          const audio = new Audio(urlToPlay);
          audio.volume = audioVolumeRef.current;
          playingAudioRef.current = audio;
          audio.play().catch(e => console.log("Audio play failed:", e));

          const dur = data.duration ?? audioDurationRef.current;
          if (dur > 0) {
            setTimeout(() => {
              if (playingAudioRef.current === audio) {
                audio.pause();
              }
            }, dur * 1000);
          }
        } catch (e) { }
      } else if (type === 'global_audio_stop') {
        if (playingAudioRef.current) {
          playingAudioRef.current.pause();
        }
      }
    };

    function connect() {
      if (disposed) return;
      setRealtimeStatus(reconnectAttempt ? 'reconnecting' : 'connecting');
      const ws = new WebSocket(wsUrl);
      currentSocket = ws;
      socketRef.current = ws;

      ws.onopen = () => {
        if (disposed || currentSocket !== ws) {
          ws.close(1000, 'stale connection');
          return;
        }
        reconnectAttempt = 0;
        lastPongAt = Date.now();
        setRealtimeStatus('connected');
        console.info(`[ws] connected: ${wsUrl}`);
        clearHeartbeat();
        heartbeatTimer = window.setInterval(() => {
          if (ws.readyState === WebSocket.OPEN) {
            if (Date.now() - lastPongAt > 45000) {
              ws.close(4000, 'heartbeat timeout');
              return;
            }
            try {
              ws.send(JSON.stringify({ type: 'ping', data: { timestamp: Date.now() } }));
            } catch (error) {
              console.error('[ws] heartbeat send failed:', error);
              ws.close(4001, 'heartbeat send failed');
            }
          }
        }, 20000);
      };

      ws.onmessage = handleMessage;
      ws.onerror = () => console.error(`[ws] connection error: ${wsUrl}`);
      ws.onclose = (event) => {
        clearHeartbeat();
        if (socketRef.current === ws) socketRef.current = null;
        if (currentSocket === ws) {
          currentSocket = null;
        }
        console.warn(`[ws] closed (code ${event.code}): ${wsUrl}`);
        scheduleReconnect();
      };
    }

    connect();
    return () => {
      disposed = true;
      clearHeartbeat();
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      reconnectTimer = null;
      if (socketRef.current === currentSocket) socketRef.current = null;
      setRealtimeStatus('disconnected');
      if (currentSocket && currentSocket.readyState < WebSocket.CLOSING) {
        currentSocket.close(1000, 'component cleanup');
      }
    };
  }, [username]);

  const handlePushToTrake = useCallback((shot) => {
    if (!shot) return;
    const shotWithUrl = { ...shot, url: getImageUrl(shot.url || shot.frame_name) || shot.url };

    setTrakeFrames(prev => {
      const incomingKey = getShotKey(shotWithUrl);
      if (incomingKey && prev.some(s => getShotKey(s) === incomingKey)) return prev;
      return [...prev, shotWithUrl];
    });

    sendRealtimeMessage({ type: 'trake_add', data: { shot: shotWithUrl } });
    setShowTrake(true);
  }, [sendRealtimeMessage]);

  const handlePushToTeam = useCallback((shot) => {
    if (!shot) return;
    sendRealtimeMessage({
      type: 'new_frame',
      data: { shot, user: { name: username, color: userColor } },
    });
  }, [username, userColor, sendRealtimeMessage]);

  const handleReplaceTrakeFrame = useCallback((newShot) => {
    if (!trakePreviewShot) return;
    setTrakeFrames(prev => {
      const index = prev.findIndex(s => s.frame_name === trakePreviewShot.frame_name);
      if (index === -1) return prev;
      const next = [...prev];
      next[index] = { ...newShot, url: getImageUrl(newShot.url || newShot.frame_name) || newShot.url };
      return next;
    });
    setTrakePreviewShot(newShot);
  }, [trakePreviewShot]);

  const handleReorderTrake = useCallback((orderedFrames) => {
    setTrakeFrames(orderedFrames);
    sendRealtimeMessage({
      type: 'trake_reorder',
      data: { frame_keys: orderedFrames.map(getShotKey).filter(Boolean) },
    });
  }, [sendRealtimeMessage]);

  const handleRemoveFromTrake = useCallback((shot) => {
    const frameKey = getShotKey(shot);
    if (!frameKey) return;
    setTrakeFrames((previous) => previous.filter((frame) => getShotKey(frame) !== frameKey));
    sendRealtimeMessage({ type: 'trake_remove', data: { frame_key: frameKey } });
  }, [sendRealtimeMessage]);

  const handleLogoutDres = () => {
    setDresSessionId(null);
    setDresEvaluationId(null);
    setDresUsername(null);
    sessionStorage.removeItem('dresSessionId');
    sessionStorage.removeItem('dresEvaluationId');
    sessionStorage.removeItem('dresUsername');
    toast.success('Logged out from DRES');
  };

  const handleJoinSession = (name, color) => {
    setUsername(name);
    setUserColor(color);
    sessionStorage.setItem('username', name);
    sessionStorage.setItem('userColor', color);
    setShowUserModal(false);
    toast.success(`Welcome, ${name}!`);
  };

  const handleInstantDresSubmit = useCallback(async (shot, forcedMode = null) => {
    if (!dresSessionId || !dresEvaluationId) {
      toast.error('DRES is not logged in.');
      return;
    }

    const effectiveMode = forcedMode || dresMode;

    if (effectiveMode === 'QA') {
      if (!shot) {
        toast.error('No frame selected for QA.');
        return;
      }
      setOpenDresSubmit(shot);
      return;
    }

    if (effectiveMode === 'Trake') {
      if (!trakeFrames || trakeFrames.length === 0) return;
      const loadingToast = toast.loading('Submitting Trake to DRES...');
      try {
        const videoId = extractVideoId(trakeFrames[0]);
        let textPayload;
        if (videoId && videoId.toUpperCase().startsWith('N')) {
          const { resolveSubmissionTimestamp } = await import('./api');
          const timestamps = await Promise.all(
            trakeFrames.map(frame => resolveSubmissionTimestamp(videoId, getDresFrameNumber(frame)))
          );
          textPayload = `TR-${videoId}-${timestamps.join(',')}`;
        } else {
          const frameIds = trakeFrames.map(frame => getDresFrameNumber(frame)).join(',');
          textPayload = `TR-${videoId}-${frameIds}`;
        }

        const payload = {
          answerSets: [{
            answers: [{
              text: textPayload
            }]
          }]
        };

        const res = await fetch(`${DRES_BASE_URL}/api/v2/submit/${dresEvaluationId}?session=${dresSessionId}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const resText = await res.text();
        if (!res.ok) throw new Error(resText || res.statusText);

        let resData = {};
        try { resData = JSON.parse(resText); } catch (e) { }

        if (resData.submission === 'CORRECT') {
          setCorrectSubmission(trakeFrames[0]);
          setWrongFrames([]);
          setTeamworkFrames([{ shot: trakeFrames[0], user: { name: username || 'ME', color: userColor || '#10b981' } }]);
          toast.success('Trake Submit CORRECT!', { id: loadingToast });
          const list = audioListRef.current;
          let trackUrl = '';
          if (list && list.length > 0) {
            const currentIndex = phonkIndexRef.current % list.length;
            phonkIndexRef.current = currentIndex + 1;
            setCurrentAudioIndex(currentIndex + 1);
            trackUrl = getAudioFileUrl(list[currentIndex]);
          }
          const payloadData = { shot: trakeFrames[0], user: { name: username, color: userColor } };
          if (trackUrl) payloadData.trackUrl = trackUrl;
          payloadData.duration = audioDurationRef.current;
          sendRealtimeMessage({ type: 'global_correct_submission', data: payloadData });
        } else if (resData.submission === 'WRONG') {
          toast.error(`Trake Submit WRONG`, { id: loadingToast });
          setWrongFrames(prev => [trakeFrames[0], ...prev]);
          sendRealtimeMessage({
            type: 'global_wrong_submission',
            data: { shot: trakeFrames[0] }
          });
        } else {
          toast.success(`Trake Submitted: ${resData.submission || 'OK'}`, { id: loadingToast });
        }
      } catch (err) {
        toast.error(`Trake Submit Error: ${err.message}`, { id: loadingToast });
      }
      return;
    }

    if (effectiveMode === 'KIS') {
      if (!shot) {
        toast.error('No frame selected for KIS.');
        return;
      }
      const loadingToast = toast.loading('Submitting KIS to DRES...');
      try {
        const videoId = extractVideoId(shot);
        if (!videoId) {
          throw new Error('Could not determine video ID for submission.');
        }
        const frameNumber = getDresFrameNumber(shot);
        const { resolveSubmissionTimestamp } = await import('./api');
        const ms = await resolveSubmissionTimestamp(videoId, frameNumber);
        toast.loading(`Submitting KIS to DRES (${videoId} @ ${ms}ms)...`, { id: loadingToast });

        const payload = {
          answerSets: [{
            answers: [{
              mediaItemName: videoId,
              start: ms,
              end: ms
            }]
          }]
        };

        const res = await fetch(`${DRES_BASE_URL}/api/v2/submit/${dresEvaluationId}?session=${dresSessionId}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const resText = await res.text();
        if (!res.ok) {
          throw new Error(resText || res.statusText);
        }
        let resData = {};
        try { resData = JSON.parse(resText); } catch (e) { }

        if (resData.submission === 'CORRECT') {
          setCorrectSubmission(shot);
          setWrongFrames([]);
          toast.success('KIS Submit CORRECT!', { id: loadingToast });
          const list = audioListRef.current;
          let trackUrl = '';
          if (list && list.length > 0) {
            const currentIndex = phonkIndexRef.current % list.length;
            phonkIndexRef.current = currentIndex + 1;
            setCurrentAudioIndex(currentIndex + 1);
            trackUrl = getAudioFileUrl(list[currentIndex]);
          }
          const payloadData = { shot, user: { name: username, color: userColor } };
          if (trackUrl) payloadData.trackUrl = trackUrl;
          payloadData.duration = audioDurationRef.current;
          sendRealtimeMessage({ type: 'global_correct_submission', data: payloadData });
        } else if (resData.submission === 'WRONG') {
          toast.error(`KIS Submit WRONG`, { id: loadingToast });
          setWrongFrames(prev => [shot, ...prev]);
          sendRealtimeMessage({ type: 'global_wrong_submission', data: { shot } });
        } else {
          toast.success(`KIS Submitted: ${resData.submission || 'OK'}`, { id: loadingToast });
        }
      } catch (err) {
        toast.error(`KIS Submit Error: ${err.message}`, { id: loadingToast });
      }
    }
  }, [dresSessionId, dresEvaluationId, dresMode, trakeFrames, username, userColor, sendRealtimeMessage]);

  useEffect(() => {
    const handleGlobalKeyDown = (e) => {
      if (document.querySelector('[data-shortcut-scope="modal"]')) return;
      const isTypingInField = ['INPUT', 'TEXTAREA'].includes(document.activeElement?.tagName);

      if (e.ctrlKey && e.shiftKey && e.code === 'Space') {
        if (e.repeat) return;
        if (activeModal) return;
        e.preventDefault();
        if (isHoveringTrakePanelRef.current) {
          handleInstantDresSubmit(null, 'Trake');
        } else if (hoveredFrameRef.current) {
          handleInstantDresSubmit(hoveredFrameRef.current);
        }
        return;
      }

      if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.code === 'KeyQ') {
        e.preventDefault();
        toggleAdvancedAsrMode();
        return;
      }

      if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.code === 'KeyG') {
        e.preventDefault();
        setIsClustered(prev => !prev);
        return;
      }

      if (isTypingInField) return;
    };
    window.addEventListener('keydown', handleGlobalKeyDown);
    return () => window.removeEventListener('keydown', handleGlobalKeyDown);
  }, [handleInstantDresSubmit, activeModal]);

  useEffect(() => {
    const handleQaCorrect = (e) => {
      const shot = e.detail?.shot;
      if (shot) {
        setCorrectSubmission(shot);
        setWrongFrames([]);
        setTeamworkFrames([{ shot, user: { name: username || 'ME', color: userColor || '#10b981' } }]);
        const list = audioListRef.current;
        let trackUrl = '';
        if (list && list.length > 0) {
          const currentIndex = phonkIndexRef.current % list.length;
          phonkIndexRef.current = currentIndex + 1;
          setCurrentAudioIndex(currentIndex + 1);
          trackUrl = getAudioFileUrl(list[currentIndex]);
        }
        const payloadData = { shot, user: { name: username, color: userColor } };
        if (trackUrl) payloadData.trackUrl = trackUrl;
        payloadData.duration = audioDurationRef.current;
        sendRealtimeMessage({ type: 'global_correct_submission', data: payloadData });
      }
    };
    const handleQaWrong = (e) => {
      const shot = e.detail?.shot;
      if (shot) {
        setWrongFrames((prev) => [shot, ...prev]);
        sendRealtimeMessage({
          type: 'global_wrong_submission',
          data: { shot }
        });
      }
    };
    window.addEventListener('dres-qa-correct', handleQaCorrect);
    window.addEventListener('dres-qa-wrong', handleQaWrong);
    return () => {
      window.removeEventListener('dres-qa-correct', handleQaCorrect);
      window.removeEventListener('dres-qa-wrong', handleQaWrong);
    };
  }, [username, userColor, sendRealtimeMessage]);

  const performSearch = async (pageNumber = 1, overrideStages = null, captureHistory = true, options = {}) => {
    const requestTimeRanges = scopeRef.current.timeRanges;
    const selectedSearchModel = pageNumber === 1
      ? normalizeSearchModel(searchModel)
      : submittedSearchModelRef.current || normalizeSearchModel(searchModel);
    const requestedSearchModel = selectedSearchModel;

    if (!requestedSearchModel) {
      toast.error('Choose search model(s).');
      setLoading(false);
      setLoadingMore(false);
      return;
    }

    if (pageNumber === 1) {
      setLoading(true);
      setTimingInfo(null);
    } else {
      setLoadingMore(true);
    }

    try {
      const pageSize = 100;
      let response;
      const sourceStages = overrideStages || stages;
      const populatedStages = sourceStages.filter(hasStageSearchInput);
      if (pageNumber === 1 && populatedStages.length === 0) {
        toast.error('Enter a search query.');
        return;
      }
      const activeStages = pageNumber === 1
        ? await enhanceStagesForSearch(populatedStages, requestedSearchModel)
        : submittedStagesRef.current || populatedStages;

      // Spatial stages are forced to BEiT-3 by the backend per stage; keep the
      // selected model set intact for other temporal stages.
      const activeSearchModel = options.forceModel || requestedSearchModel;
      const modelPayload = buildSearchModelPayload(activeSearchModel);
      const candidateFrameNames = options.candidateFrameNames || null;
      if (pageNumber === 1) {
        submittedStagesRef.current = activeStages;
        submittedSearchModelRef.current = activeSearchModel;
      }

      // Check if any stage has ASR query
      const asrStage = activeStages.find(s => s.asrActive && s.asrText?.trim());
      const hasAsrQuery = !!asrStage;
      const asrQueryText = hasAsrQuery ? asrStage.asrText.trim() : null;

      let localResults = [];

      if (advancedAsrMode === 'semantic' && hasAsrQuery) {
        // Mode 2: Advanced ASR Mode (Semantic scene chunks)
        // First searches ASR, and if OCR or text search prompt was input,
        // it filters / reranks the frames inside each block.
        const ocrStage = activeStages.find(s => s.ocrActive && s.ocrText?.trim());
        const textStage = activeStages.find(s => s.queryType === 'text' && s.queryText?.trim());
        const imageStage = activeStages.find(s => s.queryType === 'image' && s.tempImageName);

        const flatPartitions = selectedPartitions.flatMap(p => p.split(',').map(s => s.trim()));
        const payload = {
          query_text: asrQueryText,
          search_mode: asrSearchMode,
          embedding_weight: milvusWeight,
          meilisearch_weight: meilisearchWeight,
          sentence_level: false,
          page: pageNumber,
          page_size: pageSize,
          ocr_query: ocrStage ? ocrStage.ocrText.trim() : null,
          text_query: textStage ? textStage.queryText.trim() : null,
          query_image_name: imageStage ? imageStage.tempImageName : null,
          models: requestedSearchModel,
          ...(lockedVideos.length > 0 ? { video_ids: lockedVideos.map(v => v.videoId) } : {}),
          excluded_video_ids: scopeRef.current.excludedVideos.map(v => v.videoId),
          time_ranges: scopeRef.current.timeRanges,
          ...(flatPartitions.length > 0 && partitionMode === 'include' ? { video_prefixes: flatPartitions } : {}),
          ...(flatPartitions.length > 0 && partitionMode === 'exclude' ? { exclude_video_prefixes: flatPartitions } : {}),
          ...(candidateFrameNames ? { candidate_frame_names: candidateFrameNames } : {}),
        };

        const asrResponse = await searchSemanticAsr(payload);
        localResults = (asrResponse.results || []).map(chunk => ({
          ...chunk,
          shots: (chunk.shots || []).map(shot => ({
            ...shot,
            url: getImageUrl(shot.frame_name || shot.url)
          }))
        }));
        response = {
          results: localResults,
          timing_info: asrResponse.timing_info,
          is_ambiguous_search: false,
          total_results: asrResponse.total_results || localResults.length,
        };
      } else {
        // Mode 1: Normal Search Mode (advancedAsrMode === 'off' or standard search)
        // In Left Search Panel: uses OCR and ASR sentence level in index "ocr_asr".
        // Searches parallel embedding (content based retrieval) and OCR (if exists) and ASR (if exists),
        // then gets results as the joint intersection of those modality results.
        // Result in right panel is normal frames/clusters.
        if (activeStages.length === 1) {
          const stage = activeStages[0];
          const flatPartitions = selectedPartitions.flatMap(p => p.split(',').map(s => s.trim()));
          const searchData = {
            ...modelPayload,
            query_text: stage.queryType === 'text' && stage.queryText?.trim() ? stage.queryText.trim() : null,
            query_image_name: stage.queryType === 'image' ? (stage.tempImageName || null) : null,
            image_search_text: stage.queryType === 'image' && stage.imageText?.trim() ? stage.imageText.trim() : null,
            ocr_query: stage.ocrActive && stage.ocrText?.trim() ? stage.ocrText.trim() : null,
            asr_query: stage.asrActive && stage.asrText?.trim() ? stage.asrText.trim() : null,
            spatial_region: getStageSpatialRegion(stage),
            spatial_only: isStageSpatialOnly(stage),
            page: pageNumber,
            page_size: pageSize,
            ...(lockedVideos.length > 0 ? { video_ids: lockedVideos.map(v => v.videoId) } : {}),
            excluded_video_ids: scopeRef.current.excludedVideos.map(v => v.videoId),
            time_ranges: scopeRef.current.timeRanges,
            ...(flatPartitions.length > 0 && partitionMode === 'include' ? { video_prefixes: flatPartitions } : {}),
            ...(flatPartitions.length > 0 && partitionMode === 'exclude' ? { exclude_video_prefixes: flatPartitions } : {}),
            ...(candidateFrameNames ? { candidate_frame_names: candidateFrameNames } : {}),
          };

          response = await searchSingle(searchData);
        } else {
          const flatPartitions = selectedPartitions.flatMap(p => p.split(',').map(s => s.trim()));
          const payload = {
            stages: activeStages.map(s => ({
              query: s.queryType === 'text' && s.queryText?.trim() ? s.queryText.trim() : null,
              query_image_name: s.queryType === 'image' ? (s.tempImageName || null) : null,
              image_search_text: s.queryType === 'image' && s.imageText?.trim() ? s.imageText.trim() : null,
              ocr_query: s.ocrActive && s.ocrText?.trim() ? s.ocrText.trim() : null,
              asr_query: s.asrActive && s.asrText?.trim() ? s.asrText.trim() : null,
              spatial_region: getStageSpatialRegion(s),
              spatial_only: isStageSpatialOnly(s),
            })),
            ...modelPayload,
            cluster: isClustered,
            ambiguous: isAmbiguous,
            page: pageNumber,
            page_size: pageSize,
            ...(lockedVideos.length > 0 ? {
              video_ids: lockedVideos.map(v => v.videoId),
              specified_videos: lockedVideos.map(v => v.videoId)
            } : {}),
            excluded_video_ids: scopeRef.current.excludedVideos.map(v => v.videoId),
            time_ranges: scopeRef.current.timeRanges,
            ...(flatPartitions.length > 0 && partitionMode === 'include' ? { video_prefixes: flatPartitions } : {}),
            ...(flatPartitions.length > 0 && partitionMode === 'exclude' ? { exclude_video_prefixes: flatPartitions } : {}),
            ...(candidateFrameNames ? { candidate_frame_names: candidateFrameNames } : {}),
          };

          response = await searchTemporal(payload);
          if (response.temporal_debug) {
            console.info('Temporal search debug:', response.temporal_debug);
          }
        }

        if (activeStages.length === 1) {
          localResults = (response.results || []).map(cluster => ({
            ...cluster,
            best_shot: { ...cluster.best_shot, url: getImageUrl(cluster.best_shot.frame_name) },
            shots: (cluster.shots || []).map(shot => ({ ...shot, url: getImageUrl(shot.frame_name) }))
          }));
        } else {
          localResults = (response.results || []).map(seq => ({
            ...seq,
            shots: (seq.shots || []).map(shot => ({ ...shot, url: getImageUrl(shot.frame_name) })),
            clusters: (seq.clusters || []).map(cluster => ({
              ...cluster,
              best_shot: { ...cluster.best_shot, url: getImageUrl(cluster.best_shot.frame_name) },
              shots: (cluster.shots || []).map(shot => ({ ...shot, url: getImageUrl(shot.frame_name) }))
            }))
          }));
        }
      }

      if (requestTimeRanges !== scopeRef.current.timeRanges) return;
      if (pageNumber === 1) {
        setSearchResults(localResults);
        setDroppedFrameNames(new Set());
        setTimingInfo(response.timing_info);
        setResultIsAmbiguous(response.is_ambiguous_search === true);
        const activeStageById = new Map(activeStages.map((stage) => [stage.id, stage]));
        setLastFinalQueries(sourceStages.map((stage) => (
          activeStageById.has(stage.id) ? formatFinalQuery(activeStageById.get(stage.id)) : ''
        )));
      } else {
        setSearchResults(prev => [...prev, ...localResults]);
      }

      setPage(pageNumber);

      const totalFetched = pageNumber * pageSize;
      const totalAvailable = response.total_results || 0;
      const nextHasMore = totalFetched < totalAvailable && localResults.length > 0;
      setHasMore(nextHasMore);
      if (captureHistory && pageNumber === 1) {
        saveWorkspaceHistoryEntry({
          stages: sourceStages,
          submittedStages: activeStages,
          searchModel: activeSearchModel,
          submittedSearchModel: activeSearchModel,
          searchResults: pageNumber === 1
            ? localResults
            : [...(latestWorkspaceRef.current?.searchResults || []), ...localResults],
          lastFinalQueries: activeStages.map(formatFinalQuery),
          timingInfo: response.timing_info,
          resultIsAmbiguous: response.is_ambiguous_search === true,
          page: pageNumber,
          hasMore: nextHasMore,
        });
      }

      if (isMobileMenuOpen) setIsMobileMenuOpen(false);

    } catch (error) {
      toast.error("Search failed: " + error.message);
    } finally {
      setLoading(false);
      setLoadingMore(false);
    }
  };

  const performSearchRef = useRef(null);
  performSearchRef.current = performSearch;

  const handleQuickImageSearch = useCallback(async (shot) => {
    setLoading(true);
    setSearchResults([]);
    setDroppedFrameNames(new Set());
    setTimingInfo(null);

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 15000);

    try {
      let tempImageName = null;
      let imageUrl = null;

      const isDynamicVideoFrame = shot.filepath?.startsWith('dynamic-frame-')
        || shot.url?.startsWith('data:image');

      if (shot.frame_name && !isDynamicVideoFrame) {
        tempImageName = `_frame_:${shot.frame_name}`;
        imageUrl = shot.url || getImageUrl(shot.frame_name);
      } else {
        if (shot.url?.startsWith('data:image')) {
          imageUrl = shot.url;
        } else {
          imageUrl = getImageUrl(shot.url || shot.frame_name);

          if (imageUrl.startsWith('http') && !imageUrl.includes(BASE_URL.replace(/\/$/, ''))) {
            const backendHost = BASE_URL.replace(/\/$/, '');
            imageUrl = `${backendHost}/proxy_image?url=${encodeURIComponent(imageUrl)}`;
          }

          imageUrl += (imageUrl.includes('?') ? '&' : '?') + 'nocache=' + Date.now();
        }

        const res = await fetch(imageUrl, { mode: 'cors' });
        if (!res.ok) {
          throw new Error(`Failed to retrieve image from asset server.`);
        }
        const blob = await res.blob();

        const fd = new FormData();
        fd.append('image', blob, shot.frame_name || 'quick_frame.jpg');

        const backendHost = BASE_URL.replace(/\/$/, '');
        const uploadUrl = `${backendHost}/upload_image`;

        const uploadRes = await fetch(uploadUrl, {
          method: 'POST',
          body: fd,
          signal: controller.signal
        });

        clearTimeout(timeoutId);

        if (!uploadRes.ok) {
          let errorMsg = "Upload failed";
          try {
            const errData = await uploadRes.json();
            if (errData?.detail) errorMsg = errData.detail;
          } catch {
            errorMsg = "Upload failed";
          }
          throw new Error(errorMsg);
        }

        const uploadData = await uploadRes.json();
        tempImageName = uploadData.temp_image_name;
      }

      const updatedStages = [{
        ...createEmptyStage(),
        queryType: 'image',
        tempImageName: tempImageName,
        imagePreview: imageUrl,
      }];

      await performSearchRef.current?.(1, updatedStages, true, {
        forceModel: ['beit3']
      });

    } catch (err) {
      clearTimeout(timeoutId);
      console.error("Quick image search failed:", err);

      if (err.name === 'AbortError') {
        toast.error("Upload timed out. The server took too long to respond.");
      } else {
        toast.error(`Quick image search failed: ${err.message}`);
      }
      setLoading(false);
    }
  }, []);

  const executeSearch = useCallback(() => { performSearchRef.current?.(1); }, []);

  const executeAgentSearch = useCallback(async () => {
    const rawQuery = stages[0]?.queryText || stages[0]?.query || stages[0]?.imageSearchText || stages[0]?.ocrQuery || stages[0]?.asrQuery || '';
    const query = String(rawQuery).trim();
    if (!query) {
      toast.error('Please enter a query in Stage 1 to run Agent search.');
      return;
    }
    setAgentLoading(true);
    setShowAgentPanel(true);

    const activeModels = normalizeSearchModel(searchModel, DEFAULT_SEARCH_MODEL);
    const modelLabels = activeModels.join(', ');

    let finalQuery = query;
    let translatedMsg = '';
    if (translationMode !== 'off') {
      try {
        const provider = translationMode === 'gg' ? 'pad' : 'llm';
        const transRes = await enhanceQuery({
          query,
          literal_translate: true,
          translation_provider: provider,
        });
        const enhanced = transRes?.enhanced_query?.trim();
        if (enhanced && enhanced !== query) {
          finalQuery = enhanced;
          const providerLabel = translationMode === 'gg' ? 'ggTrans' : 'Auto Translate';
          translatedMsg = ` [${providerLabel}: "${finalQuery.length > 25 ? finalQuery.slice(0, 25) + '...' : finalQuery}"]`;
        }
      } catch (transErr) {
        console.warn('Agent query translation error:', transErr);
      }
    }

    setAgentQuery(finalQuery !== query ? `${finalQuery} (from: "${query}")` : query);
    toast(`🤖 Agent searching [Model: ${modelLabels}]${translatedMsg}`, { icon: '🔍' });

    try {
      const res = await runMultiAgentSearch({
        query: finalQuery,
        original_query: query,
        search_models: activeModels,
        models: activeModels,
        translation_mode: translationMode,
        k_iterations: 1,
        frame_limit: 50,
        debug: true,
      });
      const frames = res?.results || res?.selected_candidates || [];
      if (frames.length > 0) {
        setAgentFrames(frames);
        toast.success(`Agent found ${frames.length} verified frames! (Alt+L)`);
      } else {
        const allModalities = [];
        if (res?.modalities) {
          Object.values(res.modalities).forEach((m) => {
            if (m?.frames) allModalities.push(...m.frames);
          });
        }
        setAgentFrames(allModalities);
        if (allModalities.length > 0) {
          toast.success(`Agent found ${allModalities.length} candidate frames! (Alt+L)`);
        } else {
          toast('Agent finished. No matching frames found.', { icon: 'ℹ️' });
        }
      }
    } catch (err) {
      console.error('Agent search error:', err);
      toast.error(`Agent search failed: ${err.message || err}`);
    } finally {
      setAgentLoading(false);
    }
  }, [stages, searchModel, translationMode]);

  useEffect(() => {
    const handleProgress = (event) => {
      const data = event.detail;
      if (!data) return;
      if (data.results && data.results.length > 0) {
        setAgentFrames(data.results);
      } else if (data.modalities) {
        const all = [];
        Object.values(data.modalities).forEach((m) => {
          if (m?.frames) all.push(...m.frames);
        });
        if (all.length > 0) setAgentFrames(all);
      }
    };
    window.addEventListener('multiagent_loop_progress', handleProgress);
    return () => window.removeEventListener('multiagent_loop_progress', handleProgress);
  }, []);
  const applyTranslationSuggestion = useCallback((stageId, suggestedQuery, searchNow) => {
    const nextStages = stages.map((stage) => (
      stage.id === stageId ? { ...stage, queryText: suggestedQuery } : stage
    ));
    setStagesWithHistory(nextStages);
    setTranslationSuggestions((current) => {
      const next = { ...current };
      delete next[stageId];
      return next;
    });
    if (searchNow) {
      performSearchRef.current?.(1, nextStages);
    }
  }, [stages, setStagesWithHistory]);
  const handleLoadMore = useCallback(() => { performSearchRef.current?.(page + 1); }, [page]);

  const handleOpenVideoPreview = useCallback((videoId, frameId) => {
    if (!videoId) return;
    setPreviewVideoData({ videoId, frameId });
    setActiveModal('video');
  }, []);

  const executeResetRef = useRef(null);

  const executeReset = useCallback(() => {
    const nextStages = [createEmptyStage()];
    const currentSearchModel = normalizeSearchModel(latestWorkspaceRef.current?.searchModel || searchModel, DEFAULT_SEARCH_MODEL);
    submittedStagesRef.current = null;
    submittedSearchModelRef.current = currentSearchModel;
    setLockedVideos([]);
    setExcludedVideos([]);
    setSelectedPartitions([]);
    const clearedRanges = [];
    setTimeRanges(clearedRanges);
    scopeRef.current = { lockedVideos: [], excludedVideos: [], timeRanges: clearedRanges };
    setTimeRangeDraft('');
    setTimeRangeError('');
    setShowTimeRanges(false);
    setStages(nextStages);
    setSearchResults([]);
    setDroppedFrameNames(new Set());
    setDropSimilarMode(false);
    setLastFinalQueries([]);
    setResultIsAmbiguous(false);
    setIsAmbiguous(true);
    setTimingInfo(null);
    setPage(1);
    setHasMore(false);
    setLoadingMore(false);
    setContextShot(null);
  }, [searchModel]);

  useEffect(() => {
    executeResetRef.current = executeReset;
  }, [executeReset]);

  const handleResetSearch = () => {
    toast(
      (t) => (
        <div className="flex flex-col gap-3">
          <span className="text-sm font-medium text-gray-800 dark:text-gray-100">Reset the search panel?</span>
          <div className="flex gap-2">
            <button
              className="bg-red-500 hover:bg-red-600 text-white px-4 py-1.5 rounded-lg text-xs font-semibold transition-colors"
              onClick={() => { executeReset(); toast.dismiss(t.id); }}
            >
              Yes, Reset
            </button>
            <button
              className="bg-gray-200 hover:bg-gray-300 text-gray-800 px-4 py-1.5 rounded-lg text-xs font-semibold transition-colors"
              onClick={() => toast.dismiss(t.id)}
            >
              Cancel
            </button>
          </div>
        </div>
      ),
      { duration: Infinity, position: 'top-center' }
    );
  };



  return (
    <div className={`theme-${effectiveTheme} flex flex-col w-full h-screen overflow-hidden ${effectiveTheme === 'jujutsu' ? 'bg-[#050505]' : 'bg-[var(--bg-primary)]'} text-[var(--text-primary)] transition-colors duration-1000 ease-smooth relative`}>
      {theme === 'random' && (
        <div
          key={effectiveTheme}
          className="theme-shift-wash"
          aria-hidden="true"
        />
      )}

      {openDresSubmit && dresSessionId && dresMode === 'QA' && (
        <DresSubmitModal
          shot={openDresSubmit}
          sessionId={dresSessionId}
          evaluationId={dresEvaluationId}
          onClose={() => setOpenDresSubmit(null)}
        />
      )}
      {effectiveTheme === 'jujutsu' && (
        <video
          autoPlay
          loop
          muted
          playsInline
          className="absolute inset-0 w-full h-full object-cover z-0 opacity-60 pointer-events-none"
        >
          <source src="/jujutsu_kaisen.mp4" type="video/mp4" />
        </video>
      )}
      <div className="relative z-10 flex flex-col w-full h-full pointer-events-none">
        <div className="pointer-events-auto flex flex-col w-full h-full">
          <Toaster position="bottom-right" reverseOrder={false} />
          {dropPreview && (
            <DropFramesPreviewModal
              preview={dropPreview}
              confirming={dropConfirming}
              onCancel={cancelDropPreview}
              onConfirm={confirmDropPreview}
            />
          )}
          {username && realtimeStatus !== 'connected' && (
            <div className="fixed right-4 top-[78px] z-[3000] rounded-lg border border-amber-500/40 bg-amber-950/90 px-3 py-1.5 text-[10px] font-semibold text-amber-200 shadow-lg backdrop-blur">
              <i className="fas fa-rotate fa-spin mr-1.5" />
              Teamwork {realtimeStatus === 'reconnecting' ? 'reconnecting' : 'connecting'}…
            </div>
          )}

          <TopToolbar
            username={username}
            userColor={userColor}
            theme={theme}
            setTheme={setTheme}
            showTrake={showTrake}
            setShowTrake={setShowTrake}
            isClustered={isClustered}
            setIsClustered={setIsClusteredWithHistory}
            isAmbiguous={isAmbiguous}
            setIsAmbiguous={setIsAmbiguousWithHistory}
            dropSimilarMode={dropSimilarMode}
            setDropSimilarMode={setDropSimilarMode}
            searchModel={searchModel}
            setSearchModel={setSearchModel}
            translationMode={translationMode}
            setTranslationMode={setTranslationMode}
            advancedAsrMode={advancedAsrMode}
            onToggleAdvancedAsr={toggleAdvancedAsrMode}
            selectedPartitions={selectedPartitions}
            setSelectedPartitions={setSelectedPartitions}
            partitionMode={partitionMode}
            setPartitionMode={setPartitionMode}
            dresMode={dresMode}
            setDresMode={setDresMode}
            dresSessionId={dresSessionId}
            dresUsername={dresUsername}
            onOpenDresLogin={() => setActiveModal('dresLogin')}
            onLogoutDres={handleLogoutDres}
            onOpenModal={setActiveModal}
            showTimeRanges={showTimeRanges}
            onToggleTimeRanges={() => setShowTimeRanges(prev => !prev)}
            timeRangeDraft={timeRangeDraft}
            onTimeRangeChange={setTimeRangeDraft}
            timeRangeError={timeRangeError}
            timeRangeActive={timeRanges.length > 0}
            onGoBack={goBackOneStep}
            onGoForward={goForwardOneStep}
            canGoBack={goBackDepth > 0}
            canGoForward={goForwardDepth > 0}
            goBackDepth={goBackDepth}
            goForwardDepth={goForwardDepth}
            getHistoryEntries={getWorkspaceHistoryEntries}
            onRestoreHistory={handleRestoreHistoryId}
            onClearHistory={handleClearHistory}
            onReset={handleResetSearch}
            onToggleMobileMenu={() => setIsMobileMenuOpen(!isMobileMenuOpen)}
            timingInfo={timingInfo}
            audioVolume={audioVolume}
            setAudioVolume={setAudioVolume}
            audioDuration={audioDuration}
            setAudioDuration={setAudioDuration}
            audioList={audioList}
            currentAudioIndex={currentAudioIndex}
            onNextAudio={handleNextAudio}
            onPrevAudio={handlePrevAudio}
            onUploadAudio={handleUploadAudio}
            onStopAudio={handleStopAudio}
          />

          <div className={`flex flex-col flex-grow min-h-0 h-full w-full overflow-hidden ${effectiveTheme === 'jujutsu' ? 'bg-transparent' : 'bg-[var(--bg-primary)]'} relative transition-colors duration-700 ease-smooth`}>
            <div className="flex flex-row flex-grow min-h-0 w-full overflow-hidden relative">
              {isMobileMenuOpen && (
                <div
                  className="fixed inset-0 bg-black/50 z-[50] md:hidden backdrop-blur-sm"
                  onClick={() => setIsMobileMenuOpen(false)}
                />
              )}

              <div className={`
                ${isMobileMenuOpen ? 'translate-x-0' : '-translate-x-full'}
                md:translate-x-0 transition-transform duration-300 absolute md:relative z-[60] h-full shadow-2xl md:shadow-none w-[340px] max-w-[85vw] flex-shrink-0
              `}>
                <LeftSearchPanel
                  stages={stages}
                  searchModel={searchModel}
                  lastFinalQueries={lastFinalQueries}
                  translationSuggestions={translationSuggestions}
                  setStages={setStagesWithHistory}
                  setSearchModel={setSearchModel}
                  focusRequest={stageFocusRequest}
                  onFocusStage={setStageFocusRequest}
                  onSearch={executeSearch}
                  onAgentSearch={executeAgentSearch}
                  agentLoading={agentLoading}
                  onApplyTranslationSuggestion={applyTranslationSuggestion}
                  onQuickSearch={handleQuickImageSearch}
                  loading={loading}
                  theme={effectiveTheme}
                />
              </div>

              <div className="flex-1 flex flex-row min-w-0 h-full relative overflow-hidden">
                <SearchScopeContext.Provider value={searchScope}><RightResultsPanel
                  searchResults={visibleSearchResults}
                  teamworkFrames={teamworkFrames}
                  trakeFrames={trakeFrames}
                  wrongFrames={wrongFrames}
                  showTrake={showTrake}
                  loading={loading}
                  loadingMore={loadingMore}
                  hasMore={hasMore}
                  onLoadMore={handleLoadMore}
                  onPreview={handleOpenVideoPreview}
                  sendRealtimeMessage={sendRealtimeMessage}
                  username={username}
                  userColor={userColor}
                  onPushToTrake={handlePushToTrake}
                  onReorderTrake={handleReorderTrake}
                  onRemoveFromTrake={handleRemoveFromTrake}
                  onPreviewTrakeFrame={setTrakePreviewShot}
                  correctSubmission={correctSubmission}
                  onZoom={handleZoom}
                  isClustered={isClustered}
                  isAmbiguous={resultIsAmbiguous}
                  onContext={setContextShot}
                  onQuickSearch={handleQuickImageSearch}
                  onToggleLock={toggleVideoLock}
                  lockedVideoIds={lockedVideoIdList}
                  dresMode={dresMode}
                  setHoveredFrame={setHoveredFrame}
                  setIsHoveringTrakePanel={setIsHoveringTrakePanel}
                  onDresSubmit={handleInstantDresSubmit}
                  dropSimilarMode={dropSimilarMode}
                  onDropSimilarFrames={handleDropSimilarFrames}
                /></SearchScopeContext.Provider>
                {trakePreviewShot && (
                  <TrakeFramePreviewSidebar
                    shot={trakePreviewShot}
                    onClose={() => setTrakePreviewShot(null)}
                    onReplace={handleReplaceTrakeFrame}
                  />
                )}

                <AgentBottomPanel
                  isOpen={showAgentPanel}
                  onClose={() => setShowAgentPanel(false)}
                  onOpen={() => setShowAgentPanel(true)}
                  agentFrames={agentFrames}
                  agentLoading={agentLoading}
                  currentQuery={agentQuery}
                  searchModel={searchModel}
                  translationMode={translationMode}
                  onClearFrames={() => setAgentFrames([])}
                  onZoom={handleZoom}
                  onPreview={handleOpenVideoPreview}
                  onContext={setContextShot}
                  onQuickSearch={handleQuickImageSearch}
                  onToggleLock={toggleVideoLock}
                  lockedVideoIds={lockedVideoIdList}
                  onPushToTeam={handlePushToTeam}
                  onPushToTrake={handlePushToTrake}
                  onSubmitDres={handleInstantDresSubmit}
                />
              </div>
            </div>

          </div>

          {showUserModal && <UsernameModal onJoin={handleJoinSession} />}
          {activeModal === 'help' && <HelpModal onClose={() => setActiveModal(null)} />}
          {activeModal === 'settings' && (
            <SettingsModal
              isOpen={true}
              onClose={() => setActiveModal(null)}
              asrSearchMode={asrSearchMode}
              setAsrSearchMode={setAsrSearchMode}
              meilisearchWeight={meilisearchWeight}
              setMeilisearchWeight={setMeilisearchWeight}
              milvusWeight={milvusWeight}
              setMilvusWeight={setMilvusWeight}
              theme={effectiveTheme}
            />
          )}
          {activeModal === 'dresLogin' && (
            <DresLoginModal
              onClose={() => setActiveModal(null)}
              sessionId={dresSessionId}
              evaluationId={dresEvaluationId}
              onLogout={handleLogoutDres}
              onLoginSuccess={(sessionId, evaluationId, username) => {
                setDresSessionId(sessionId);
                setDresEvaluationId(evaluationId);
                if (username) {
                  setDresUsername(username);
                  sessionStorage.setItem('dresUsername', username);
                }
                sessionStorage.setItem('dresSessionId', sessionId);
                if (evaluationId) {
                  sessionStorage.setItem('dresEvaluationId', evaluationId);
                } else {
                  sessionStorage.removeItem('dresEvaluationId');
                }
              }}
            />
          )}
          {activeModal === 'video' && previewVideoData && (
            <VideoPreviewModal
              videoId={previewVideoData.videoId}
              initialFrame={previewVideoData.frameId}
              onClose={() => {
                setActiveModal(null);
                setPreviewVideoData(null);
              }}
              socketRef={socketRef}
              sendRealtimeMessage={sendRealtimeMessage}
              username={username}
              userColor={userColor}
              wrongFrames={wrongFrames}
              onDresSubmit={handleInstantDresSubmit}
              onPushToTrake={handlePushToTrake}
            />
          )}

          {contextShot && (
            <FrameContextModal
              shotData={contextShot}
              setHoveredFrame={setHoveredFrame}
              onClose={() => setContextShot(null)}
              onZoom={handleZoom}
              onPreview={handleOpenVideoPreview}
              sendRealtimeMessage={sendRealtimeMessage}
              username={username}
              userColor={userColor}
              onSubmitDres={handleInstantDresSubmit}
              onContext={setContextShot}
              onQuickSearch={handleQuickImageSearch}
              wrongFrames={wrongFrames}
              correctSubmission={correctSubmission}
            />
          )}

          {zoomedImage && (
            <FrameZoomModal
              zoomedImage={zoomedImage}
              onClose={() => setZoomedImage(null)}
            />
          )}

          {(lockedVideos.length > 0 || excludedVideos.length > 0 || timeRanges.length > 0) && (
            <div className="fixed bottom-0 left-0 right-0 z-[100] bg-[var(--card-bg)] border-t border-[var(--border-color)] backdrop-blur-md">
              <div className="flex items-center gap-3 px-4 py-2 overflow-x-auto">
                <button onClick={() => setShowTimeRanges(true)} title="Time range search (Alt+5)" className="text-xs whitespace-nowrap">
                  <i className="fas fa-clock mr-1" />{timeRanges.length ? timeRanges.map(r => `${r.start}-${r.end}`).join('; ') + ' s' : 'Time range'}
                </button>
                <span className="text-[10px] font-bold whitespace-nowrap"><i className="fas fa-ban text-red-500 mr-1" />Excluded ({excludedVideos.length})</span>
                {excludedVideos.map(v => (
                  <button key={v.videoId} onClick={() => toggleVideoExclusion({ video_id: v.videoId })} title={`Click to include ${v.videoId} again`} className="flex-shrink-0 flex items-center gap-2 border border-red-400 rounded-lg px-2 py-1">
                    <img src={v.thumbnailUrl} alt="" className="w-8 h-8 rounded object-cover" />
                    <span className="text-[11px] font-mono">{v.videoId}</span><i className="fas fa-times text-xs" />
                  </button>
                ))}
                <span className="text-[10px] font-bold text-[var(--text-secondary)] uppercase tracking-wider flex-shrink-0">
                  <i className="fas fa-lock text-[var(--accent-primary)] mr-1"></i>Locked ({lockedVideos.length})
                </span>
                {lockedVideos.map(v => (
                  <div
                    key={v.videoId}
                    className="flex-shrink-0 flex items-center gap-2 bg-[var(--glass-bg)] border border-[var(--border-color)] rounded-lg px-2 py-1 cursor-pointer hover:border-red-400 group transition-all"
                    onClick={() => toggleVideoLock({ video_id: v.videoId, frame_name: v.frameName, url: v.thumbnailUrl })}
                    title={`Click to unlock ${v.videoId}`}
                  >
                    <img src={v.thumbnailUrl} alt={v.videoId} className="w-8 h-8 rounded object-cover" />
                    <span className="text-[11px] font-mono text-[var(--text-primary)]">{v.videoId}</span>
                    <i className="fas fa-times text-[8px] text-[var(--text-secondary)] group-hover:text-red-500 ml-1"></i>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
