"use client";

import React, { useState, useEffect, useRef } from "react";

interface ProsodyMetrics {
  duration_s: number;
  speech_duration_s: number;
  pause_duration_s: number;
  pause_ratio: number;
  pause_to_speech_ratio?: number;
  pause_count: number;
  mean_pause_s?: number;
  longest_pause_s?: number;
  word_count?: number;
  words_per_minute: number;
  articulation_wpm: number;
  f0_mean_hz: number;
  f0_std_hz: number;
  f0_std_semitones?: number;
  pitch_cov_percent: number;
  flat_affect_detected: boolean;
  psychomotor_retardation_risk: boolean;
  clinical_insights: string[];
}

interface TurnProsody extends ProsodyMetrics {
  turn_idx: number;
  offset_s: number;
}

interface ProsodyTelemetry extends ProsodyMetrics {
  turns?: TurnProsody[];
}

const formatClock = (seconds: number) =>
  `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;

interface ClinicalFlag {
  flag_id: string;
  turn_idx?: number;
  symptom_severity: "low" | "moderate" | "severe";
  safety_risk: "none" | "review" | "urgent";
  cluster: string;
  four_p_factor: string;
  idiom_id?: string;
  idiom_gloss?: string;
  verbatim_quote: string;
  english_translation: string;
  contextual_justification: string;
  guideline_id: string;
  evidence_citation: string;
  guideline_title?: string;
  guideline_source?: string;
  citation_status?: "verified" | "excerpt_substituted" | "guideline_reassigned";
  audio_start: number;
  audio_end: number;
  verified_in_audio: boolean;
}

interface IntakeSessionSummary {
  session_id: string;
  patient_language: string;
  total_turns: number;
  immediate_safety_risk: boolean;
  safety_review_required?: boolean;
  summary_narrative: string;
  transcript: string;
  ranked_flags: ClinicalFlag[];
  audio_url?: string;
  prosody?: ProsodyTelemetry;
  deployment_region?: string | null;
  recording_consent?: boolean | null;
  ai_consent?: boolean | null;
  consent_version?: string | null;
  finalized_at?: string | null;
  reviews?: SavedReview[];
}

interface SavedReview {
  session_id: string;
  flag_id: string;
  is_warranted: boolean;
  revised_symptom_severity?: ClinicalFlag["symptom_severity"] | null;
  revised_safety_risk?: ClinicalFlag["safety_risk"] | null;
  clinician_notes: string;
  reviewer_id?: string | null;
  timestamp: string;
}

const API_BASE = "http://localhost:8000";
const TOKEN_STORAGE_KEY = "clinician_token";

interface ReviewDraft {
  is_warranted: boolean;
  revised_symptom_severity: "" | ClinicalFlag["symptom_severity"];
  revised_safety_risk: "" | ClinicalFlag["safety_risk"];
  clinician_notes: string;
  status: "idle" | "saving" | "saved" | "error";
  error?: string;
  savedAt?: string;
}

// Timestamps from the backend are UTC without a zone suffix.
const formatSavedAt = (iso: string) => new Date(iso.endsWith("Z") ? iso : `${iso}Z`).toLocaleString();

const draftFromSaved = (r: SavedReview): ReviewDraft => ({
  is_warranted: r.is_warranted,
  revised_symptom_severity: r.revised_symptom_severity ?? "",
  revised_safety_risk: r.revised_safety_risk ?? "",
  clinician_notes: r.clinician_notes,
  status: "saved",
  savedAt: r.timestamp,
});

const WAVEFORM_BARS = 600;

const formatTime = (s: number) => {
  const m = Math.floor(s / 60);
  const rest = s - m * 60;
  return `${m}:${rest.toFixed(2).padStart(5, "0")}`;
};

const riskColor = (risk: ClinicalFlag["safety_risk"]) =>
  risk === "urgent" ? "#f43f5e" : risk === "review" ? "#f59e0b" : "#2dd4bf";

// Peak amplitude per bar, normalized to 0..1, from the decoded master recording.
async function computePeaks(url: string, bars: number): Promise<{ peaks: number[]; duration: number }> {
  const buf = await (await fetch(url)).arrayBuffer();
  const ctx = new AudioContext();
  try {
    const audio = await ctx.decodeAudioData(buf);
    const data = audio.getChannelData(0);
    const size = Math.max(1, Math.floor(data.length / bars));
    const peaks: number[] = [];
    let max = 0;
    for (let i = 0; i < bars; i++) {
      let peak = 0;
      const end = Math.min(data.length, (i + 1) * size);
      for (let j = i * size; j < end; j++) {
        const v = Math.abs(data[j]);
        if (v > peak) peak = v;
      }
      peaks.push(peak);
      if (peak > max) max = peak;
    }
    return { peaks: peaks.map((p) => (max > 0 ? p / max : 0)), duration: audio.duration };
  } finally {
    ctx.close();
  }
}

const emptyDraft = (): ReviewDraft => ({
  is_warranted: true,
  revised_symptom_severity: "",
  revised_safety_risk: "",
  clinician_notes: "",
  status: "idle",
});

export default function ClinicianDashboard() {
  const [token, setToken] = useState<string>("");
  const [tokenInput, setTokenInput] = useState<string>("");
  const [authError, setAuthError] = useState<string>("");
  const [sessions, setSessions] = useState<IntakeSessionSummary[]>([]);
  const [selectedSessionId, setSelectedSessionId] = useState<string>("");
  const [loading, setLoading] = useState<boolean>(false);
  const [audioSrc, setAudioSrc] = useState<string>("");
  const [reviews, setReviews] = useState<Record<string, ReviewDraft>>({});
  const [peaks, setPeaks] = useState<number[]>([]);
  const [audioDuration, setAudioDuration] = useState<number>(0);
  const [playhead, setPlayhead] = useState<number>(0);
  const [activeFlagId, setActiveFlagId] = useState<string>("");
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const stopAtRef = useRef<number | null>(null);
  const rafRef = useRef<number | null>(null);

  const sessionData = sessions.find((s) => s.session_id === selectedSessionId) ?? null;

  const authHeaders = (t: string) => ({ Authorization: `Bearer ${t}` });

  const signOut = (message = "") => {
    try { sessionStorage.removeItem(TOKEN_STORAGE_KEY); } catch {}
    setToken("");
    setSessions([]);
    setSelectedSessionId("");
    setAuthError(message);
  };

  const fetchSessions = async (t: string) => {
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/api/clinician/sessions`, { headers: authHeaders(t) });
      if (res.status === 401) {
        signOut("That clinician token was rejected. Check the token printed in the backend log.");
        return;
      }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data: IntakeSessionSummary[] = await res.json();
      setToken(t);
      setAuthError("");
      try { sessionStorage.setItem(TOKEN_STORAGE_KEY, t); } catch {}
      setSessions(data);
      // Show each flag's latest saved review, without discarding a review the clinician is still editing.
      setReviews((prev) => {
        const next = { ...prev };
        for (const s of data) {
          for (const r of s.reviews ?? []) {
            const key = `${s.session_id}::${r.flag_id}`;
            if (!next[key] || next[key].status === "saved") next[key] = draftFromSaved(r);
          }
        }
        return next;
      });
      setSelectedSessionId((current) =>
        data.some((s) => s.session_id === current) ? current : data[0]?.session_id ?? ""
      );
    } catch (e) {
      console.error("Failed to load sessions:", e);
      setAuthError("Could not reach the backend at " + API_BASE + ".");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let saved: string | null = null;
    try { saved = sessionStorage.getItem(TOKEN_STORAGE_KEY); } catch {}
    // eslint-disable-next-line react-hooks/set-state-in-effect
    if (saved) fetchSessions(saved);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // The audio route requires the bearer token, which an <audio src> can't send, so load it as a blob.
  useEffect(() => {
    if (!token || !sessionData?.audio_url) return;
    let objectUrl = "";
    let cancelled = false;
    fetch(sessionData.audio_url, { headers: authHeaders(token) })
      .then((res) => (res.ok ? res.blob() : null))
      .then((blob) => {
        if (cancelled || !blob) return;
        objectUrl = URL.createObjectURL(blob);
        setAudioSrc(objectUrl);
      })
      .catch((e) => console.error("Failed to load session audio:", e));
    return () => {
      cancelled = true;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      setAudioSrc("");
    };
  }, [token, sessionData?.audio_url]);

  useEffect(() => {
    if (!audioSrc) {
      // eslint-disable-next-line react-hooks/set-state-in-effect
      setPeaks([]);
      setAudioDuration(0);
      setPlayhead(0);
      return;
    }
    let cancelled = false;
    computePeaks(audioSrc, WAVEFORM_BARS)
      .then(({ peaks, duration }) => {
        if (cancelled) return;
        setPeaks(peaks);
        setAudioDuration(duration);
      })
      .catch((e) => console.error("Failed to draw waveform:", e));
    return () => {
      cancelled = true;
    };
  }, [audioSrc]);

  // Track the playhead every frame so a phrase stops on its last word, not up to 250ms later.
  const tick = () => {
    const el = audioRef.current;
    if (!el) return;
    setPlayhead(el.currentTime);
    if (stopAtRef.current !== null && el.currentTime >= stopAtRef.current) {
      el.pause();
      el.currentTime = stopAtRef.current;
      stopAtRef.current = null;
      setActiveFlagId("");
    }
    if (!el.paused) rafRef.current = requestAnimationFrame(tick);
  };

  const startTicking = () => {
    if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    rafRef.current = requestAnimationFrame(tick);
  };

  useEffect(() => () => {
    if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
  }, []);

  const seekTo = (seconds: number) => {
    const el = audioRef.current;
    if (!el) return;
    stopAtRef.current = null;
    setActiveFlagId("");
    el.currentTime = seconds;
    setPlayhead(seconds);
  };

  const playPhrase = (flag: ClinicalFlag) => {
    const el = audioRef.current;
    if (!el || !flag.verified_in_audio) return;
    el.currentTime = flag.audio_start;
    stopAtRef.current = flag.audio_end;
    setActiveFlagId(flag.flag_id);
    el.play().catch((e) => console.error("Playback failed:", e));
  };

  const reviewKey = (sid: string, fid: string) => `${sid}::${fid}`;

  const updateDraft = (key: string, patch: Partial<ReviewDraft>) =>
    setReviews((prev) => ({ ...prev, [key]: { ...(prev[key] ?? emptyDraft()), ...patch } }));

  const submitReview = async (sid: string, flag: ClinicalFlag) => {
    const key = reviewKey(sid, flag.flag_id);
    const draft = reviews[key] ?? emptyDraft();
    updateDraft(key, { status: "saving", error: undefined });
    try {
      const res = await fetch(`${API_BASE}/api/clinician/review`, {
        method: "POST",
        headers: { ...authHeaders(token), "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sid,
          flag_id: flag.flag_id,
          is_warranted: draft.is_warranted,
          revised_symptom_severity: draft.revised_symptom_severity || null,
          revised_safety_risk: draft.revised_safety_risk || null,
          clinician_notes: draft.clinician_notes,
        }),
      });
      if (res.status === 401) {
        signOut("Your clinician token is no longer valid. Sign in again.");
        return;
      }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const saved: SavedReview = await res.json();
      updateDraft(key, { status: "saved", savedAt: saved.timestamp });
    } catch (e) {
      console.error("Failed to submit review:", e);
      updateDraft(key, { status: "error", error: "Review was not saved. Try again." });
    }
  };

  const deleteSession = async (sid: string) => {
    if (!window.confirm(`Permanently delete ${sid}? Its transcript, summary, reviews and recording will be erased. This cannot be undone.`)) return;
    try {
      const res = await fetch(`${API_BASE}/api/clinician/sessions/${sid}`, {
        method: "DELETE",
        headers: authHeaders(token),
      });
      if (res.status === 401) {
        signOut("Your clinician token is no longer valid. Sign in again.");
        return;
      }
      if (!res.ok && res.status !== 404) throw new Error(`HTTP ${res.status}`);
      setReviews((prev) => Object.fromEntries(Object.entries(prev).filter(([k]) => !k.startsWith(`${sid}::`))));
      await fetchSessions(token);
    } catch (e) {
      console.error("Failed to delete session:", e);
      window.alert("The session was not deleted. Try again.");
    }
  };

  if (!token) {
    return (
      <main className="min-h-screen bg-slate-950 text-slate-100 flex items-center justify-center p-6">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (tokenInput.trim()) fetchSessions(tokenInput.trim());
          }}
          className="w-full max-w-sm bg-slate-900/70 border border-slate-800 rounded-xl p-6 space-y-4"
        >
          <h1 className="text-lg font-bold text-white">Clinician sign in</h1>
          <p className="text-xs text-slate-400">
            Enter the clinician token. It is the CLINICIAN_TOKEN env var, or the token printed in the backend log at startup.
          </p>
          <input
            type="password"
            value={tokenInput}
            onChange={(e) => setTokenInput(e.target.value)}
            placeholder="Clinician token"
            autoFocus
            className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200 focus:outline-none focus:ring-1 focus:ring-teal-400"
          />
          {authError && <p className="text-xs text-rose-400">{authError}</p>}
          <button
            type="submit"
            disabled={loading || !tokenInput.trim()}
            className="w-full bg-teal-500 hover:bg-teal-400 disabled:opacity-50 text-slate-950 font-semibold rounded-lg py-2 text-sm"
          >
            {loading ? "Checking..." : "Open dashboard"}
          </button>
        </form>
      </main>
    );
  }

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 p-6 md:p-10">
      <div className="max-w-7xl mx-auto space-y-6">
        {/* Header */}
        <header className="flex flex-col md:flex-row md:items-center justify-between pb-6 border-b border-slate-800 gap-4">
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-white flex items-center gap-2">
              <span className="w-3 h-3 rounded-full bg-teal-400"></span>
              Clinical Audit & Telemetry Dashboard
            </h1>
            <p className="text-sm text-slate-400 mt-1">
              Grounded Evidence Review • Cross-Cultural Idioms • Acoustic Vocal Biomarkers
            </p>
          </div>

          <div className="flex items-center gap-3">
            <label className="text-xs uppercase font-medium text-slate-400">Session:</label>
            <select
              value={selectedSessionId}
              onChange={(e) => setSelectedSessionId(e.target.value)}
              className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-slate-200 focus:outline-none focus:ring-1 focus:ring-teal-400"
            >
              {sessions.map((s) => (
                <option key={s.session_id} value={s.session_id}>
                  {s.immediate_safety_risk ? "⚠ " : s.safety_review_required ? "◆ " : ""}{s.session_id} ({s.patient_language.toUpperCase()})
                </option>
              ))}
            </select>
            <button
              onClick={() => fetchSessions(token)}
              className="text-xs text-slate-400 hover:text-slate-200 border border-slate-700 rounded-lg px-2.5 py-1.5"
            >
              Refresh
            </button>
            {sessionData && (
              <button
                onClick={() => deleteSession(sessionData.session_id)}
                className="text-xs text-rose-400 hover:text-rose-300 border border-rose-900 rounded-lg px-2.5 py-1.5"
              >
                Delete session
              </button>
            )}
            <button
              onClick={() => signOut()}
              className="text-xs text-slate-400 hover:text-slate-200 border border-slate-700 rounded-lg px-2.5 py-1.5"
            >
              Sign out
            </button>
          </div>
        </header>

        {loading ? (
          <div className="py-20 text-center text-slate-400 animate-pulse">Loading clinical session telemetry...</div>
        ) : sessionData ? (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            
            {/* Left 2 Cols: Summary, Transcript & Acoustic Telemetry */}
            <div className="lg:col-span-2 space-y-6">
              
              {/* Clinical Narrative Card */}
              <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 shadow-sm">
                <h2 className="text-xs uppercase font-bold tracking-wider text-teal-400 mb-2">Diagnostic Synthesis</h2>
                <p className="text-sm text-slate-300 leading-relaxed">{sessionData.summary_narrative}</p>
                <div className="mt-4 flex gap-4 text-xs text-slate-400 border-t border-slate-800/80 pt-3">
                  <span>Language: <strong className="text-slate-200">{sessionData.patient_language.toUpperCase()}</strong></span>
                  {sessionData.deployment_region && (
                    <span>Region: <strong className="text-slate-200">{sessionData.deployment_region}</strong></span>
                  )}
                  <span>Consent: <strong className={sessionData.recording_consent && sessionData.ai_consent ? "text-emerald-400" : "text-amber-400"}>
                    {sessionData.recording_consent && sessionData.ai_consent ? `RECORDED${sessionData.consent_version ? ` (v${sessionData.consent_version})` : ""}` : "NOT ON FILE"}
                  </strong></span>
                  <span>Turns: <strong className="text-slate-200">{sessionData.total_turns}</strong></span>
                  <span>Immediate Risk: <strong className={sessionData.immediate_safety_risk ? "text-rose-400" : "text-emerald-400"}>
                    {sessionData.immediate_safety_risk ? "CRITICAL TRIGGERED" : "CLEAR"}
                  </strong></span>
                  {sessionData.safety_review_required && (
                    <span>Safety Check: <strong className="text-amber-400">REVIEW NEEDED</strong></span>
                  )}
                </div>
              </section>

              {/* Acoustic Prosody Telemetry Card */}
              {sessionData.prosody && (
                <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 shadow-sm space-y-4">
                  <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
                    <h2 className="text-xs uppercase font-bold tracking-wider text-teal-400 flex items-center gap-2">
                      <span>🎙️</span> Acoustic Prosody Biomarkers
                    </h2>
                    <div className="flex gap-2">
                      {sessionData.prosody.flat_affect_detected && (
                        <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-rose-500/20 text-rose-300 border border-rose-500/30">
                          ⚠️ Blunted / Flat Affect
                        </span>
                      )}
                      {sessionData.prosody.psychomotor_retardation_risk && (
                        <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-amber-500/20 text-amber-300 border border-amber-500/30">
                          ⏱️ Psychomotor Slowing
                        </span>
                      )}
                      {!sessionData.prosody.flat_affect_detected && !sessionData.prosody.psychomotor_retardation_risk && (
                        <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                          ✓ Normal Vocal Dynamics
                        </span>
                      )}
                    </div>
                  </div>

                  {/* 4 Metric Tiles */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-3">
                      <span className="text-[10px] text-slate-400 uppercase font-medium">Pitch Variability</span>
                      <p className="text-lg font-bold text-white mt-1">±{sessionData.prosody.f0_std_hz} <span className="text-xs font-normal text-slate-400">Hz</span></p>
                      <span className="text-[11px] text-slate-500">
                        Mean: {sessionData.prosody.f0_mean_hz} Hz
                        {sessionData.prosody.f0_std_semitones !== undefined && ` • ${sessionData.prosody.f0_std_semitones} st`}
                      </span>
                    </div>

                    <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-3">
                      <span className="text-[10px] text-slate-400 uppercase font-medium">Speech Rate</span>
                      <p className="text-lg font-bold text-white mt-1">{sessionData.prosody.words_per_minute} <span className="text-xs font-normal text-slate-400">WPM</span></p>
                      <span className="text-[11px] text-slate-500">Artic: {sessionData.prosody.articulation_wpm} WPM</span>
                    </div>

                    <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-3">
                      <span className="text-[10px] text-slate-400 uppercase font-medium">Pause Ratio</span>
                      <p className="text-lg font-bold text-white mt-1">{Math.round(sessionData.prosody.pause_ratio * 100)}%</p>
                      <span className="text-[11px] text-slate-500">
                        {sessionData.prosody.pause_to_speech_ratio !== undefined
                          ? `Pause:speech ${sessionData.prosody.pause_to_speech_ratio.toFixed(2)}`
                          : `${sessionData.prosody.pause_duration_s}s total pause`}
                      </span>
                    </div>

                    <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-3">
                      <span className="text-[10px] text-slate-400 uppercase font-medium">Hesitation Latency</span>
                      <p className="text-lg font-bold text-white mt-1">{sessionData.prosody.pause_count} <span className="text-xs font-normal text-slate-400">pauses</span></p>
                      <span className="text-[11px] text-slate-500">
                        &gt;350ms{sessionData.prosody.longest_pause_s ? ` • longest ${sessionData.prosody.longest_pause_s}s` : ""}
                      </span>
                    </div>
                  </div>

                  {/* Insights Bullet points */}
                  <div className="bg-slate-950/40 rounded-lg p-3 border border-slate-800/60">
                    <h3 className="text-[11px] font-semibold text-slate-400 uppercase mb-1">Clinical Acoustic Observations:</h3>
                    <ul className="text-xs text-slate-300 space-y-1 list-disc list-inside">
                      {sessionData.prosody.clinical_insights.map((insight, idx) => (
                        <li key={idx}>{insight}</li>
                      ))}
                    </ul>
                  </div>

                  {/* Per-turn breakdown */}
                  {sessionData.prosody.turns && sessionData.prosody.turns.length > 0 && (
                    <div className="overflow-x-auto">
                      <h3 className="text-[11px] font-semibold text-slate-400 uppercase mb-1">Per-Turn Telemetry</h3>
                      <table className="w-full text-xs text-slate-300">
                        <thead className="text-[10px] uppercase text-slate-500 text-left">
                          <tr>
                            <th className="py-1 pr-3 font-medium">Turn</th>
                            <th className="py-1 pr-3 font-medium">Start</th>
                            <th className="py-1 pr-3 font-medium">Pitch SD</th>
                            <th className="py-1 pr-3 font-medium">WPM</th>
                            <th className="py-1 pr-3 font-medium">Pause %</th>
                            <th className="py-1 pr-3 font-medium">Pauses</th>
                            <th className="py-1 font-medium">Signals</th>
                          </tr>
                        </thead>
                        <tbody>
                          {sessionData.prosody.turns.map((turn) => (
                            <tr key={turn.turn_idx} className="border-t border-slate-800/80">
                              <td className="py-1 pr-3">{turn.turn_idx + 1}</td>
                              <td className="py-1 pr-3 font-mono">{formatClock(turn.offset_s)}</td>
                              <td className="py-1 pr-3">
                                {turn.f0_mean_hz > 0 ? `±${turn.f0_std_hz} Hz` : "–"}
                              </td>
                              <td className="py-1 pr-3">{turn.words_per_minute > 0 ? turn.words_per_minute : "–"}</td>
                              <td className="py-1 pr-3">{Math.round(turn.pause_ratio * 100)}%</td>
                              <td className="py-1 pr-3">{turn.pause_count}</td>
                              <td className="py-1 space-x-1">
                                {turn.flat_affect_detected && <span className="text-rose-300">Flat</span>}
                                {turn.psychomotor_retardation_risk && <span className="text-amber-300">Slowed</span>}
                                {!turn.flat_affect_detected && !turn.psychomotor_retardation_risk && <span className="text-slate-500">–</span>}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </section>
              )}

              {/* Full Transcript */}
              <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 shadow-sm">
                <h2 className="text-xs uppercase font-bold tracking-wider text-slate-400 mb-3">Verbatim Intake Transcript</h2>
                {audioSrc && (
                  <div className="mb-3 space-y-2">
                    {peaks.length > 0 && audioDuration > 0 && (
                      <div
                        className="relative h-20 bg-slate-950/70 border border-slate-800/80 rounded-lg cursor-pointer overflow-hidden"
                        onClick={(e) => {
                          const rect = e.currentTarget.getBoundingClientRect();
                          seekTo(((e.clientX - rect.left) / rect.width) * audioDuration);
                        }}
                      >
                        <svg viewBox={`0 0 ${peaks.length} 100`} preserveAspectRatio="none" className="absolute inset-0 w-full h-full">
                          {peaks.map((p, i) => (
                            <rect key={i} x={i} width={0.7} y={50 - Math.max(1, p * 48)} height={Math.max(2, p * 96)} fill="#475569" />
                          ))}
                        </svg>
                        {sessionData.ranked_flags.filter((f) => f.verified_in_audio).map((f) => (
                          <button
                            key={f.flag_id}
                            title={`${f.verbatim_quote} (${formatTime(f.audio_start)} to ${formatTime(f.audio_end)})`}
                            onClick={(e) => {
                              e.stopPropagation();
                              playPhrase(f);
                            }}
                            className="absolute top-0 bottom-0 border-x"
                            style={{
                              left: `${(f.audio_start / audioDuration) * 100}%`,
                              width: `${Math.max(0.4, ((f.audio_end - f.audio_start) / audioDuration) * 100)}%`,
                              backgroundColor: `${riskColor(f.safety_risk)}${activeFlagId === f.flag_id ? "66" : "33"}`,
                              borderColor: riskColor(f.safety_risk),
                            }}
                          />
                        ))}
                        <div
                          className="absolute top-0 bottom-0 w-px bg-white pointer-events-none"
                          style={{ left: `${(playhead / audioDuration) * 100}%` }}
                        />
                      </div>
                    )}
                    <audio
                      ref={audioRef}
                      controls
                      src={audioSrc}
                      className="w-full"
                      onPlay={startTicking}
                      onSeeked={(e) => setPlayhead(e.currentTarget.currentTime)}
                      onPause={() => {
                        if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
                      }}
                    />
                  </div>
                )}
                <div dir="auto" className="p-3 bg-slate-950/70 border border-slate-800/80 rounded-lg text-sm text-slate-300 font-mono leading-relaxed">
                  {sessionData.transcript || "No transcript recorded for this session."}
                </div>
              </section>
            </div>

            {/* Right 1 Col: Evidence-Grounded Clinical Flags */}
            <div className="space-y-4">
              <h2 className="text-xs uppercase font-bold tracking-wider text-slate-400">
                Extracted Clinical Flags ({sessionData.ranked_flags.length})
              </h2>

              <div className="space-y-3">
                {sessionData.ranked_flags.map((flag) => (
                  <div
                    key={flag.flag_id}
                    className="bg-slate-900/70 border border-slate-800 rounded-xl p-4 space-y-2.5 shadow-sm hover:border-slate-700 transition"
                  >
                    {/* Header Badges */}
                    <div className="flex items-center justify-between">
                      <span className={`px-2 py-0.5 rounded text-[11px] font-semibold uppercase ${
                        flag.safety_risk === "urgent" ? "bg-rose-500/20 text-rose-300 border border-rose-500/30" :
                        flag.safety_risk === "review" ? "bg-amber-500/20 text-amber-300 border border-amber-500/30" :
                        "bg-slate-800 text-slate-400"
                      }`}>
                        Risk: {flag.safety_risk}
                      </span>
                      <span className={`px-2 py-0.5 rounded text-[11px] font-semibold uppercase ${
                        flag.symptom_severity === "severe" ? "bg-rose-900/30 text-rose-400" :
                        flag.symptom_severity === "moderate" ? "bg-amber-900/30 text-amber-400" :
                        "bg-slate-800 text-slate-300"
                      }`}>
                        Sev: {flag.symptom_severity}
                      </span>
                    </div>

                    {/* Verbatim Quote */}
                    <blockquote className="border-l-2 border-teal-500 pl-3 text-xs italic text-slate-200">
                      &ldquo;<bdi>{flag.verbatim_quote}</bdi>&rdquo;
                    </blockquote>

                    {flag.verified_in_audio ? (
                      <button
                        onClick={() => playPhrase(flag)}
                        disabled={!audioSrc}
                        className="text-[11px] text-teal-300 hover:text-teal-200 disabled:opacity-50 font-mono"
                      >
                        {activeFlagId === flag.flag_id ? "■ Playing" : "▶ Play phrase"} {formatTime(flag.audio_start)} to {formatTime(flag.audio_end)}
                      </button>
                    ) : (
                      <p className="text-[11px] text-slate-500">Quote not found word for word in the recording.</p>
                    )}

                    {/* Translation & Cultural Formulation */}
                    {flag.english_translation !== flag.verbatim_quote && (
                      <p className="text-[11px] text-slate-400">
                        <strong className="text-slate-300">Gloss:</strong> {flag.english_translation}
                      </p>
                    )}

                    {/* 4P Formulation & Cluster */}
                    <div className="flex gap-2 text-[10px] text-slate-400">
                      <span className="bg-slate-800 px-1.5 py-0.5 rounded uppercase">{flag.four_p_factor}</span>
                      <span className="bg-slate-800 px-1.5 py-0.5 rounded uppercase">{flag.cluster}</span>
                    </div>

                    {/* Evidence & Guideline Grounding */}
                    <div className="border-t border-slate-800/80 pt-2 text-[11px] space-y-1">
                      <div className="flex items-center gap-1.5 text-teal-400 font-mono text-[10px]">
                        <span>📜</span>
                        <strong>{flag.guideline_id}</strong>
                        {flag.citation_status && flag.citation_status !== "verified" && (
                          <span
                            className="bg-amber-500/10 text-amber-400 px-1.5 py-0.5 rounded font-sans"
                            title="The model's citation did not match the guideline text, so the guideline excerpt is shown instead."
                          >
                            {flag.citation_status === "guideline_reassigned" ? "guideline auto-assigned" : "excerpt auto-quoted"}
                          </span>
                        )}
                      </div>
                      {flag.guideline_title && (
                        <p className="text-slate-300 text-[10px]" title={flag.guideline_source}>{flag.guideline_title}</p>
                      )}
                      <p className="text-slate-400 text-[10px] leading-normal">{flag.evidence_citation}</p>
                    </div>

                    {/* Clinician Review */}
                    {(() => {
                      const key = reviewKey(sessionData.session_id, flag.flag_id);
                      const draft = reviews[key] ?? emptyDraft();
                      return (
                        <div className="border-t border-slate-800/80 pt-2 space-y-2 text-[11px]">
                          <div className="flex gap-3 text-slate-300">
                            <label className="flex items-center gap-1">
                              <input
                                type="radio"
                                checked={draft.is_warranted}
                                onChange={() => updateDraft(key, { is_warranted: true, status: "idle" })}
                              />
                              Warranted
                            </label>
                            <label className="flex items-center gap-1">
                              <input
                                type="radio"
                                checked={!draft.is_warranted}
                                onChange={() => updateDraft(key, { is_warranted: false, status: "idle" })}
                              />
                              Not warranted
                            </label>
                          </div>
                          <div className="flex gap-2">
                            <select
                              value={draft.revised_symptom_severity}
                              onChange={(e) => updateDraft(key, { revised_symptom_severity: e.target.value as ReviewDraft["revised_symptom_severity"], status: "idle" })}
                              className="flex-1 bg-slate-950 border border-slate-700 rounded px-1.5 py-1 text-slate-200"
                            >
                              <option value="">Severity: keep</option>
                              <option value="low">Severity: low</option>
                              <option value="moderate">Severity: moderate</option>
                              <option value="severe">Severity: severe</option>
                            </select>
                            <select
                              value={draft.revised_safety_risk}
                              onChange={(e) => updateDraft(key, { revised_safety_risk: e.target.value as ReviewDraft["revised_safety_risk"], status: "idle" })}
                              className="flex-1 bg-slate-950 border border-slate-700 rounded px-1.5 py-1 text-slate-200"
                            >
                              <option value="">Risk: keep</option>
                              <option value="none">Risk: none</option>
                              <option value="review">Risk: review</option>
                              <option value="urgent">Risk: urgent</option>
                            </select>
                          </div>
                          <textarea
                            value={draft.clinician_notes}
                            onChange={(e) => updateDraft(key, { clinician_notes: e.target.value, status: "idle" })}
                            placeholder="Clinician notes"
                            rows={2}
                            className="w-full bg-slate-950 border border-slate-700 rounded px-2 py-1 text-slate-200"
                          />
                          <div className="flex items-center justify-between">
                            <span className={draft.status === "error" ? "text-rose-400" : "text-emerald-400"}>
                              {draft.status === "saved"
                                ? draft.savedAt ? `Reviewed ${formatSavedAt(draft.savedAt)}` : "Review saved"
                                : draft.status === "error" ? draft.error : ""}
                            </span>
                            <button
                              onClick={() => submitReview(sessionData.session_id, flag)}
                              disabled={draft.status === "saving"}
                              className="bg-teal-500 hover:bg-teal-400 disabled:opacity-50 text-slate-950 font-semibold rounded px-2.5 py-1"
                            >
                              {draft.status === "saving" ? "Saving..." : "Submit review"}
                            </button>
                          </div>
                        </div>
                      );
                    })()}
                  </div>
                ))}
              </div>
            </div>

          </div>
        ) : (
          <div className="py-20 text-center text-slate-500">No finalized sessions yet. Complete an intake consultation to view telemetry.</div>
        )}
      </div>
    </main>
  );
}