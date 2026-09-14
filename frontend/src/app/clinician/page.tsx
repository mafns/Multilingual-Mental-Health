"use client";

import React, { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import RegionsPlugin from "wavesurfer.js/dist/plugins/regions.esm.js";
import { Play, Pause, AlertTriangle, CheckCircle2, XCircle, Clock, ShieldAlert, RefreshCw, FileText } from "lucide-react";

interface ClinicalFlag {
  flag_id: string;
  severity: "critical" | "severe" | "moderate" | "low";
  cluster: "trauma_stressor" | "affect_mood" | "behavior_coping" | "somatic";
  verbatim_quote: string;
  english_translation: string;
  contextual_justification: string;
  audio_start: number;
  audio_end: number;
}

interface IntakeSessionSummary {
  session_id: string;
  patient_language: string;
  total_turns: number;
  immediate_safety_risk: boolean;
  summary_narrative: string;
  transcript?: string;
  ranked_flags: ClinicalFlag[];
  audio_url?: string;
}

const SEVERITY_BADGES = {
  critical: "bg-red-500/20 text-red-400 border-red-500/40",
  severe: "bg-orange-500/20 text-orange-400 border-orange-500/40",
  moderate: "bg-amber-500/20 text-amber-300 border-amber-500/40",
  low: "bg-slate-500/20 text-slate-300 border-slate-500/40",
};

const SEVERITY_REGION_COLORS = {
  critical: "rgba(239, 68, 68, 0.35)",
  severe: "rgba(249, 115, 22, 0.30)",
  moderate: "rgba(245, 158, 11, 0.25)",
  low: "rgba(100, 116, 139, 0.20)",
};

interface HighlightedTranscriptProps {
  transcript: string;
  flags: ClinicalFlag[];
  onFlagClick: (flag: ClinicalFlag) => void;
  activeFlagId?: string;
}

function HighlightedTranscript({ transcript, flags, onFlagClick, activeFlagId }: HighlightedTranscriptProps) {
  if (!transcript) {
    return <p className="text-xs text-slate-500 italic">No spoken transcript recorded for this session.</p>;
  }

  interface TextMatch {
    start: number;
    end: number;
    flag: ClinicalFlag;
  }

  const matches: TextMatch[] = [];
  flags.forEach((flag) => {
    if (!flag.verbatim_quote) return;
    const lowerTranscript = transcript.toLowerCase();
    const lowerQuote = flag.verbatim_quote.toLowerCase().trim();
    if (!lowerQuote) return;

    let searchIdx = 0;
    while ((searchIdx = lowerTranscript.indexOf(lowerQuote, searchIdx)) !== -1) {
      matches.push({
        start: searchIdx,
        end: searchIdx + lowerQuote.length,
        flag,
      });
      searchIdx += lowerQuote.length;
    }
  });

  matches.sort((a, b) => a.start - b.start);

  const nonOverlapping: TextMatch[] = [];
  let lastEnd = 0;
  for (const m of matches) {
    if (m.start >= lastEnd) {
      nonOverlapping.push(m);
      lastEnd = m.end;
    }
  }

  const elements: React.ReactNode[] = [];
  let cursor = 0;

  nonOverlapping.forEach((m, idx) => {
    if (m.start > cursor) {
      elements.push(<span key={`text-${idx}`}>{transcript.slice(cursor, m.start)}</span>);
    }

    const isSelected = activeFlagId === m.flag.flag_id;
    const severityClasses = {
      critical: "bg-red-500/25 border-b-2 border-red-500 text-red-200 hover:bg-red-500/40",
      severe: "bg-orange-500/25 border-b-2 border-orange-500 text-orange-200 hover:bg-orange-500/40",
      moderate: "bg-amber-500/25 border-b-2 border-amber-500 text-amber-200 hover:bg-amber-500/40",
      low: "bg-slate-700/60 border-b-2 border-slate-500 text-slate-200 hover:bg-slate-700/80",
    }[m.flag.severity] || "bg-sky-500/20 text-sky-200";

    elements.push(
      <mark
        key={`match-${idx}`}
        onClick={() => onFlagClick(m.flag)}
        className={`cursor-pointer px-1.5 py-0.5 rounded font-medium transition duration-150 inline-block mx-0.5 ${severityClasses} ${
          isSelected ? "ring-2 ring-sky-400 ring-offset-1 ring-offset-slate-900" : ""
        }`}
        title={`[${m.flag.severity.toUpperCase()}] ${m.flag.contextual_justification}`}
      >
        {transcript.slice(m.start, m.end)}
        <span className="ml-1 text-[9px] uppercase font-bold tracking-wider opacity-75">
          ({m.flag.severity})
        </span>
      </mark>
    );

    cursor = m.end;
  });

  if (cursor < transcript.length) {
    elements.push(<span key="text-end">{transcript.slice(cursor)}</span>);
  }

  return (
    <div className="bg-slate-950 p-4 rounded-xl border border-slate-800/80 text-slate-300 text-xs leading-relaxed select-text font-sans">
      {elements}
    </div>
  );
}

export default function ClinicianDashboard() {
  const [sessions, setSessions] = useState<IntakeSessionSummary[]>([]);
  const [selectedSession, setSelectedSession] = useState<IntakeSessionSummary | null>(null);
  const [selectedFlag, setSelectedFlag] = useState<ClinicalFlag | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [reviewNotes, setReviewNotes] = useState("");
  const [revisedSeverity, setRevisedSeverity] = useState<string>("");
  const [statusMessage, setStatusMessage] = useState("");
  const [loading, setLoading] = useState(false);

  const waveformRef = useRef<HTMLDivElement>(null);
  const wavesurfer = useRef<WaveSurfer | null>(null);
  const regionsPlugin = useRef<any>(null);

  const fetchSessions = async () => {
    setLoading(true);
    try {
      const res = await fetch("http://localhost:8000/api/clinician/sessions");
      if (res.ok) {
        const data: IntakeSessionSummary[] = await res.json();
        setSessions(data);
        if (data.length > 0 && !selectedSession) {
          setSelectedSession(data[0]);
          if (data[0].ranked_flags.length > 0) {
            setSelectedFlag(data[0].ranked_flags[0]);
            setRevisedSeverity(data[0].ranked_flags[0].severity);
          }
        }
      }
    } catch (err) {
      console.error("Failed to load sessions:", err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchSessions();
  }, []);

  // Initialize WaveSurfer with RegionsPlugin
  useEffect(() => {
    if (!waveformRef.current) return;

    const wsRegions = RegionsPlugin.create();
    regionsPlugin.current = wsRegions;

    wavesurfer.current = WaveSurfer.create({
      container: waveformRef.current,
      waveColor: "#334155",
      progressColor: "#ef4444",
      cursorColor: "#f8fafc",
      barWidth: 2,
      barGap: 3,
      height: 64,
      normalize: true,
      plugins: [wsRegions],
    });

    wavesurfer.current.on("play", () => setIsPlaying(true));
    wavesurfer.current.on("pause", () => setIsPlaying(false));

    return () => {
      wavesurfer.current?.destroy();
    };
  }, []);

  // Sync session audio to WaveSurfer
  useEffect(() => {
    if (!wavesurfer.current || !selectedSession?.audio_url) return;

    wavesurfer.current.load(selectedSession.audio_url);
    setIsPlaying(false);
  }, [selectedSession?.audio_url]);

  // Render colored regions onto waveform once audio is ready
  useEffect(() => {
    if (!wavesurfer.current || !regionsPlugin.current || !selectedSession) return;

    const renderRegions = () => {
      regionsPlugin.current?.clearRegions();

      selectedSession.ranked_flags.forEach((flag) => {
        regionsPlugin.current?.addRegion({
          id: flag.flag_id,
          start: flag.audio_start,
          end: flag.audio_end,
          color: SEVERITY_REGION_COLORS[flag.severity] || "rgba(56, 189, 248, 0.25)",
          drag: false,
          resize: false,
        });
      });
    };

    wavesurfer.current.on("ready", renderRegions);

    const unsubscribeClick = regionsPlugin.current.on("region-clicked", (region: any, e: MouseEvent) => {
      e.stopPropagation();
      const targetFlag = selectedSession.ranked_flags.find((f) => f.flag_id === region.id);
      if (targetFlag) {
        jumpToFlag(targetFlag);
      }
    });

    return () => {
      wavesurfer.current?.un("ready", renderRegions);
      if (typeof unsubscribeClick === "function") unsubscribeClick();
    };
  }, [selectedSession]);

  const handleAudioUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const audioUrl = URL.createObjectURL(file);
    wavesurfer.current?.load(audioUrl);
    setIsPlaying(false);
  };

  const jumpToFlag = (flag: ClinicalFlag) => {
    setSelectedFlag(flag);
    setRevisedSeverity(flag.severity);
    if (wavesurfer.current) {
      wavesurfer.current.setTime(flag.audio_start);
      wavesurfer.current.play();
    }
  };

  const submitReview = async (isWarranted: boolean) => {
    if (!selectedFlag) return;

    const payload = {
      flag_id: selectedFlag.flag_id,
      is_warranted: isWarranted,
      revised_severity: revisedSeverity || selectedFlag.severity,
      clinician_notes: reviewNotes,
    };

    try {
      const res = await fetch("http://localhost:8000/api/clinician/review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (res.ok) {
        setStatusMessage(`Logged evaluation for ${selectedFlag.flag_id}`);
        setReviewNotes("");
        setTimeout(() => setStatusMessage(""), 3000);
      }
    } catch (err) {
      console.error("Submission failed:", err);
    }
  };

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 p-6">
      <div className="max-w-7xl mx-auto space-y-6">
        <header className="flex items-center justify-between border-b border-slate-800 pb-4">
          <div>
            <h1 className="text-xl font-bold text-white flex items-center gap-2">
              <ShieldAlert className="text-red-400" size={20} />
              Clinician Intake Review & Calibration
            </h1>
            <p className="text-xs text-slate-400">
              Severity-ranked intake triage with acoustic context and human-in-the-loop calibration.
            </p>
          </div>
          <div className="flex items-center gap-3">
            <button
              onClick={fetchSessions}
              className="flex items-center gap-1 px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-200 rounded-md transition"
            >
              <RefreshCw size={13} className={loading ? "animate-spin" : ""} /> Refresh Queue
            </button>
            <input
              type="file"
              accept="audio/*"
              onChange={handleAudioUpload}
              className="text-xs text-slate-400 file:mr-3 file:py-1.5 file:px-3 file:rounded-md file:border-0 file:bg-slate-800 file:text-slate-200 hover:file:bg-slate-700 cursor-pointer"
            />
          </div>
        </header>

        {/* Audio Waveform Player with Regions */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase text-slate-400">Audio Playhead & Regions</span>
            {selectedFlag && (
              <span className="text-xs text-sky-400 font-mono">
                Active Interval: {selectedFlag.audio_start}s - {selectedFlag.audio_end}s ({selectedFlag.severity})
              </span>
            )}
          </div>
          <div ref={waveformRef} className="w-full" />
          <div className="flex items-center gap-3 pt-1">
            <button
              onClick={() => wavesurfer.current?.playPause()}
              className="p-2 rounded bg-slate-800 hover:bg-slate-700 text-white"
            >
              {isPlaying ? <Pause size={16} /> : <Play size={16} />}
            </button>
            <span className="text-xs text-slate-500">
              Colored bands mark flagged intervals. Click any region or transcript phrase to jump playback.
            </span>
          </div>
        </div>

        {/* 3-Column Layout: Queue, Session Analysis & Transcript, Calibration */}
        <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
          {/* Column 1: Intake Queue */}
          <div className="lg:col-span-1 space-y-3">
            <h2 className="text-xs font-semibold uppercase text-slate-400 tracking-wider">
              Triage Queue ({sessions.length})
            </h2>
            <div className="space-y-2">
              {sessions.map((s) => (
                <div
                  key={s.session_id}
                  onClick={() => {
                    setSelectedSession(s);
                    if (s.ranked_flags.length > 0) {
                      setSelectedFlag(s.ranked_flags[0]);
                      setRevisedSeverity(s.ranked_flags[0].severity);
                    } else {
                      setSelectedFlag(null);
                    }
                  }}
                  className={`p-3 rounded-xl border cursor-pointer transition ${
                    selectedSession?.session_id === s.session_id
                      ? "border-sky-500 bg-sky-500/10"
                      : "border-slate-800 bg-slate-900 hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-center justify-between mb-1">
                    <span className="text-xs font-mono font-bold text-white">{s.session_id}</span>
                    <span className="text-[10px] uppercase font-semibold px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
                      {s.patient_language}
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    {s.immediate_safety_risk && (
                      <span className="text-[10px] font-bold text-red-400 bg-red-950/80 px-1.5 py-0.5 rounded border border-red-500/40">
                        CRISIS ALERT
                      </span>
                    )}
                    <span className="text-xs text-slate-400">{s.ranked_flags.length} flags</span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Column 2: Session Analysis, Highlighted Transcript & Flags */}
          <div className="lg:col-span-2 space-y-4">
            {selectedSession ? (
              <>
                {/* Clinical Narrative */}
                <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-2">
                  <span className="text-xs font-semibold uppercase text-slate-400 tracking-wider">
                    Clinical Narrative
                  </span>
                  <p className="text-xs text-slate-300 leading-relaxed">
                    {selectedSession.summary_narrative}
                  </p>
                </div>

                {/* Patient Transcript with Highlighted Problematic Phrases */}
                <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold uppercase text-slate-400 tracking-wider flex items-center gap-1.5">
                      <FileText size={13} className="text-sky-400" /> Spoken Transcript & Problematic Phrases
                    </span>
                    <span className="text-[11px] text-slate-500">Click highlighted text to seek audio</span>
                  </div>
                  <HighlightedTranscript
                    transcript={selectedSession.transcript || ""}
                    flags={selectedSession.ranked_flags}
                    onFlagClick={jumpToFlag}
                    activeFlagId={selectedFlag?.flag_id}
                  />
                </div>

                {/* Extracted & Disambiguated Flags List */}
                <div className="space-y-3">
                  <h2 className="text-xs font-semibold uppercase text-slate-400 tracking-wider">
                    Extracted & Disambiguated Flags ({selectedSession.ranked_flags.length})
                  </h2>
                  <div className="space-y-3">
                    {selectedSession.ranked_flags.map((flag) => (
                      <div
                        key={flag.flag_id}
                        onClick={() => jumpToFlag(flag)}
                        className={`cursor-pointer p-4 rounded-xl border transition ${
                          SEVERITY_BADGES[flag.severity] || "border-slate-800 bg-slate-900"
                        } ${selectedFlag?.flag_id === flag.flag_id ? "ring-2 ring-sky-400" : ""}`}
                      >
                        <div className="flex items-center justify-between mb-1.5">
                          <span className="text-xs font-bold uppercase tracking-wider">
                            {flag.severity} • {flag.cluster.replace("_", " ")}
                          </span>
                          <span className="text-xs text-slate-400 flex items-center gap-1 font-mono">
                            <Clock size={12} /> {flag.audio_start}s - {flag.audio_end}s
                          </span>
                        </div>
                        <p className="text-sm font-medium text-white mb-1">
                          "{flag.verbatim_quote}"
                        </p>
                        <p className="text-xs text-slate-300 italic mb-2">
                          Gloss: {flag.english_translation}
                        </p>
                        <p className="text-xs text-slate-400 border-t border-slate-800/80 pt-2">
                          <strong className="text-slate-300">Contextual Justification:</strong>{" "}
                          {flag.contextual_justification}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              </>
            ) : (
              <p className="text-xs text-slate-500">No session selected.</p>
            )}
          </div>

          {/* Column 3: Clinician Calibration Panel */}
          <div className="lg:col-span-1 bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4">
            <h2 className="text-xs font-semibold uppercase text-slate-400 tracking-wider">
              Verification & Ground Truth
            </h2>

            {selectedFlag ? (
              <div className="space-y-4 text-xs">
                <div>
                  <label className="text-slate-400 block mb-1">Target Flag</label>
                  <p className="font-mono text-sky-400 text-sm">{selectedFlag.flag_id}</p>
                </div>

                <div>
                  <label className="text-slate-400 block mb-1">Calibrate Severity</label>
                  <select
                    value={revisedSeverity}
                    onChange={(e) => setRevisedSeverity(e.target.value)}
                    className="w-full bg-slate-950 border border-slate-800 rounded p-2 text-slate-200"
                  >
                    <option value="critical">Critical</option>
                    <option value="severe">Severe</option>
                    <option value="moderate">Moderate</option>
                    <option value="low">Low</option>
                  </select>
                </div>

                <div>
                  <label className="text-slate-400 block mb-1">Clinician Notes</label>
                  <textarea
                    rows={4}
                    value={reviewNotes}
                    onChange={(e) => setReviewNotes(e.target.value)}
                    placeholder="Document clinical judgment regarding pragmatic idiom usage, tone congruence, or false positive dismissal..."
                    className="w-full bg-slate-950 border border-slate-800 rounded p-2 text-slate-200"
                  />
                </div>

                <div className="grid grid-cols-2 gap-2 pt-2">
                  <button
                    onClick={() => submitReview(true)}
                    className="flex items-center justify-center gap-1.5 py-2 px-3 bg-emerald-600 hover:bg-emerald-500 text-white font-medium rounded transition"
                  >
                    <CheckCircle2 size={14} /> Warranted
                  </button>
                  <button
                    onClick={() => submitReview(false)}
                    className="flex items-center justify-center gap-1.5 py-2 px-3 bg-red-600/80 hover:bg-red-600 text-white font-medium rounded transition"
                  >
                    <XCircle size={14} /> Dismiss
                  </button>
                </div>

                {statusMessage && (
                  <p className="text-center text-emerald-400 text-xs font-mono">{statusMessage}</p>
                )}
              </div>
            ) : (
              <p className="text-xs text-slate-500">
                Select a flag from the center column to verify and calibrate.
              </p>
            )}
          </div>
        </div>
      </div>
    </main>
  );
}