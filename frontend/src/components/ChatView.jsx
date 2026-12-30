import React, { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { 
  Send, Scale, BookOpen, Layers, ChevronDown, ChevronUp, 
  SlidersHorizontal, Loader2, CheckCircle2,
  Sparkles, Binary, Search, Compass, Cpu, FileText, Copy, Check
} from 'lucide-react';

/* ─────────────────────────────────────────────────────────────────────────────
   Markdown Pre-processor & Formatting Normalizer
   Converts collapsed tables and bare legal headers into pristine markdown
───────────────────────────────────────────────────────────────────────────── */
function formatLegalMarkdown(raw) {
  if (!raw || typeof raw !== 'string') return '';
  let text = raw;

  // 1. Normalize line breaks around horizontal dividers
  text = text.replace(/\n[-*_]{3,}\n/g, '\n\n---\n\n');

  // 2. Convert bare Roman numeral headings (e.g. "IV. LITIGATION LIFE-CYCLE & TURNAROUND TIME SUMMARY") into markdown ###
  text = text.replace(
    /(?:^|\n)([I|V|X]{1,4}\.\s+[A-Z0-9\s\-–&,/()':]+)(?=\n|$)/g,
    (match, heading) => `\n\n### ⏱️ ${heading.trim()}\n\n`
  );

  // 3. Fix collapsed table rows on single lines separated by '| |' or '||'
  text = text.replace(/\|\s*\|\s*(?=[A-Za-z0-9\*~:])/g, '|\n| ');

  // 4. Ensure table block starts with a blank line from previous text, but rows within remain single-line
  text = text.replace(/([^\n|])\n(\|.+?\|)/g, '$1\n\n$2');

  // 5. Ensure NO blank lines inside a table block (remove \n\n between table rows)
  text = text.replace(/(\|[^\n]+)\n\s*\n\s*(\|)/g, '$1\n$2');

  // 6. Fix orphaned bullet markers followed by newlines before text (e.g. "• \n" or "- \n")
  text = text.replace(/(?:^|\n)\s*[-*•]\s*\n+(?=[A-Za-z0-9*#])/g, '\n- ');

  // 7. Normalize triple+ newlines before list items so they don't break lists into disjoint loose blocks
  text = text.replace(/\n{3,}(?=[-*\d]\s)/g, '\n\n');

  return text;
}

const markdownComponents = {
  h1: ({ node, ...props }) => (
    <h1 className="block text-lg md:text-xl font-serif font-bold text-white mt-6 mb-3 tracking-wide leading-snug" {...props} />
  ),
  h2: ({ node, ...props }) => (
    <h2 className="block text-base md:text-lg font-serif font-bold text-orange-400 mt-5 mb-2.5 tracking-wide leading-snug" {...props} />
  ),
  h3: ({ node, ...props }) => (
    <h3 className="block text-sm md:text-base font-serif font-bold text-white mt-4 mb-2 leading-snug" {...props} />
  ),
  h4: ({ node, ...props }) => (
    <h4 className="block text-xs md:text-sm font-serif font-semibold text-orange-300 mt-3.5 mb-1.5 uppercase tracking-wider leading-snug" {...props} />
  ),
  p: ({ node, ...props }) => (
    <p className="text-sm md:text-[15px] text-zinc-200 leading-7 my-2.5 font-sans" {...props} />
  ),
  strong: ({ node, ...props }) => (
    <strong className="font-semibold text-white" {...props} />
  ),
  blockquote: ({ node, ...props }) => (
    <blockquote className="border-l-2 border-orange-500/70 pl-4 pr-3 my-3 text-zinc-300 italic bg-orange-950/20 py-2.5 rounded-r-xl" {...props} />
  ),
  ul: ({ node, ...props }) => (
    <ul className="my-3 space-y-2 text-sm md:text-[15px] text-zinc-300 list-disc list-outside pl-5 marker:text-orange-400" {...props} />
  ),
  ol: ({ node, ...props }) => (
    <ol className="my-3 space-y-2 text-sm md:text-[15px] text-zinc-300 list-decimal list-outside pl-5 marker:text-orange-400" {...props} />
  ),
  li: ({ node, children, ...props }) => (
    <li className="leading-relaxed text-zinc-200 pl-1 my-1.5 [&>p]:inline [&>p]:my-0 [&>p]:leading-relaxed" {...props}>
      {children}
    </li>
  ),
  hr: () => (
    <hr className="my-5 border-none h-px bg-gradient-to-r from-transparent via-orange-900/30 to-transparent" />
  ),
  table: ({ node, ...props }) => (
    <div className="my-4 overflow-x-auto rounded-xl bg-white/[0.02] p-1">
      <table className="w-full text-left text-xs text-zinc-200 divide-y divide-white/[0.06]" {...props} />
    </div>
  ),
  thead: ({ node, ...props }) => (
    <thead className="bg-orange-950/50 text-[11px] font-mono uppercase tracking-wider text-orange-300" {...props} />
  ),
  tbody: ({ node, ...props }) => (
    <tbody className="divide-y divide-white/[0.03]" {...props} />
  ),
  tr: ({ node, ...props }) => (
    <tr className="hover:bg-white/[0.02] transition-colors" {...props} />
  ),
  th: ({ node, ...props }) => (
    <th className="px-3.5 py-2.5 font-semibold text-zinc-200" {...props} />
  ),
  td: ({ node, ...props }) => (
    <td className="px-3.5 py-2.5 font-sans leading-relaxed" {...props} />
  ),
  code: ({ inline, className, children, ...props }) => (
    inline ? (
      <code className="px-1.5 py-0.5 rounded bg-white/[0.06] text-orange-300 font-mono text-[11px]" {...props}>
        {children}
      </code>
    ) : (
      <pre className="p-3 my-2 rounded-xl bg-black/40 text-zinc-300 font-mono text-xs overflow-x-auto">
        <code {...props}>{children}</code>
      </pre>
    )
  ),
};

/* ─────────────────────────────────────────────────────────────────────────────
   Multi-Stage RAG Pipeline Transparency Inspector
   Allows users to inspect 5–6 candidate precedent results at each retrieval stage
───────────────────────────────────────────────────────────────────────────── */
function PipelineTransparency({ steps, isLive = false, onOpenSources }) {
  const [openStages, setOpenStages] = useState({});
  const [allExpanded, setAllExpanded] = useState(false);
  const [expandedExcerpts, setExpandedExcerpts] = useState({});

  const toggleStage = (stepNum) => {
    setOpenStages(prev => ({ ...prev, [stepNum]: !prev[stepNum] }));
  };

  const toggleExcerpt = (key) => {
    setExpandedExcerpts(prev => ({ ...prev, [key]: !prev[key] }));
  };

  const toggleAll = () => {
    if (allExpanded) {
      setOpenStages({});
      setAllExpanded(false);
    } else {
      const next = {};
      steps.forEach(s => { next[s.step] = true; });
      setOpenStages(next);
      setAllExpanded(true);
    }
  };

  if (!steps || steps.length === 0) return null;

  return (
    <div className="rounded-2xl bg-[#1a1824] border border-white/[0.09] overflow-hidden my-3">
      {/* Header bar */}
      <div className="p-3.5 flex items-center justify-between bg-[#201d2b] border-b border-white/[0.07]">
        <div className="flex items-center gap-2 text-xs font-mono">
          <Layers className="w-4 h-4 text-orange-500" />
          <span className="text-zinc-200 font-semibold tracking-wide">
            Multi-Stage RAG Pipeline ({steps.length} Stages)
          </span>
        </div>
        <button
          type="button"
          onClick={toggleAll}
          className="text-[11px] font-mono text-orange-400 hover:text-orange-300 px-2.5 py-1 rounded-lg bg-orange-950/50 border border-orange-500/20 hover:bg-orange-950/80 transition-all flex items-center gap-1"
        >
          {allExpanded ? 'Collapse All' : 'Expand All Stages'}
        </button>
      </div>

      {/* Stage Accordion Items */}
      <div className="divide-y divide-white/[0.06]">
        {steps.map((st) => {
          const isOpen = !!openStages[st.step];
          const candidates = st.data?.candidates || [];
          const hasCandidates = candidates.length > 0;
          const isVector = Boolean(st.data?.dim || st.data?.preview);

          return (
            <div key={st.step} className="transition-colors">
              {/* Stage Summary Row */}
              <button
                type="button"
                onClick={() => toggleStage(st.step)}
                className="w-full px-4 py-3 flex items-center justify-between text-left hover:bg-white/[0.03] transition-all group"
              >
                <div className="flex items-center gap-3 min-w-0">
                  <div className="w-6 h-6 rounded-lg bg-orange-950/70 text-orange-400 font-mono text-xs font-bold flex items-center justify-center shrink-0">
                    #{st.step}
                  </div>
                  <div className="truncate">
                    <span className="text-xs font-medium text-zinc-200 group-hover:text-white block truncate">
                      {st.name || st.data?.name || `Stage ${st.step}`}
                    </span>
                    <span className="text-[10px] font-mono text-zinc-500 block truncate">
                      {st.data?.metric || st.desc || 'Completed'}
                    </span>
                  </div>
                </div>

                <div className="flex items-center gap-2.5 shrink-0 ml-3">
                  {st.data?.duration !== undefined && (
                    <span className="text-[11px] font-mono text-zinc-400 px-2 py-0.5 rounded-md bg-white/[0.03]">
                      {st.data.duration}s
                    </span>
                  )}
                  {hasCandidates && (
                    <span className="hidden sm:inline-block text-[10px] font-mono text-orange-300 bg-orange-950/60 px-2.5 py-0.5 rounded-md">
                      {Math.min(5, candidates.length)} Items
                    </span>
                  )}
                  {isOpen ? (
                    <ChevronUp className="w-4 h-4 text-zinc-400 group-hover:text-zinc-200" />
                  ) : (
                    <ChevronDown className="w-4 h-4 text-zinc-500 group-hover:text-zinc-300" />
                  )}
                </div>
              </button>

              {/* Stage Detailed Inspector Body */}
              {isOpen && (
                <div className="px-4 pb-4 pt-2 bg-[#14131c] space-y-3">
                  {/* Stage Description & Metadata */}
                  {(st.data?.desc || st.desc) && (
                    <div className="text-xs text-zinc-400 font-sans leading-relaxed">
                      {st.data?.desc || st.desc}
                    </div>
                  )}

                  {/* Stage 1 Parameters Inspector */}
                  {isVector && (
                    <div className="space-y-2 p-3 rounded-xl bg-[#1a1824] border border-white/[0.08]">
                      <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 text-[11px] font-mono">
                        <div className="bg-[#211f2d] border border-white/[0.07] p-2 rounded-lg">
                          <span className="text-zinc-500 block">Encoder</span>
                          <span className="text-zinc-200 font-medium">{st.data?.model || 'BAAI/bge-base-en-v1.5'}</span>
                        </div>
                        <div className="bg-[#211f2d] border border-white/[0.07] p-2 rounded-lg">
                          <span className="text-zinc-500 block">Vector Dimensions</span>
                          <span className="text-zinc-200 font-medium">{st.data?.dim || 768} dims</span>
                        </div>
                        <div className="bg-[#211f2d] border border-white/[0.07] p-2 rounded-lg col-span-2 sm:col-span-1">
                          <span className="text-zinc-500 block">Execution Latency</span>
                          <span className="text-orange-400 font-medium">{st.data?.duration || 0}s</span>
                        </div>
                      </div>
                      {st.data?.preview && (
                        <div className="p-2.5 rounded-lg bg-[#0e0d14] border border-white/[0.07] font-mono text-[10px] text-zinc-400 break-all">
                          <span className="text-orange-400 font-bold block mb-1">Dense Normalized Vector Coordinates:</span>
                          {st.data.preview}
                        </div>
                      )}
                    </div>
                  )}

                  {/* Candidates / Stage Items */}
                  {hasCandidates && (
                    <div className="space-y-2 pt-1">
                      <div className="space-y-2">
                        {candidates.slice(0, 5).map((cand, cIdx) => {
                          const excKey = `${st.step}-${cIdx}`;
                          const isExpanded = !!expandedExcerpts[excKey];

                          return (
                            <div
                              key={cIdx}
                              className="p-3.5 rounded-xl bg-[#1a1824] hover:bg-[#222030] border border-white/[0.08] transition-all space-y-2"
                            >
                              {/* Header: Rank + Case Title + Date */}
                              <div className="flex items-center justify-between gap-2">
                                <div className="flex items-center gap-2 min-w-0">
                                  <span className="text-[10px] font-mono font-bold px-2 py-0.5 rounded bg-orange-950/80 text-orange-300 shrink-0">
                                    Level {cand.rank || cIdx + 1}
                                  </span>
                                  <span className="text-xs font-semibold text-zinc-100 truncate">
                                    {cand.case_name}
                                  </span>
                                </div>
                                <span className="text-[10px] font-mono text-zinc-400 shrink-0 bg-white/[0.04] px-2 py-0.5 rounded">
                                  {cand.date || 'SC'}
                                </span>
                              </div>

                              {/* Subtitle: Court + Metric Badge */}
                              <div className="flex items-center justify-between text-[10px] font-mono text-zinc-400">
                                <span>{cand.court || 'Supreme Court of India'}</span>
                                <span className="text-orange-400 font-semibold bg-orange-950/40 px-2 py-0.5 rounded">
                                  {cand.metric}
                                </span>
                              </div>

                              {/* Score Bar if applicable */}
                              {cand.score !== undefined && (
                                <div className="w-full bg-white/[0.05] h-1.5 rounded-full overflow-hidden mt-1">
                                  <div
                                    className="bg-orange-600 h-full rounded-full"
                                    style={{ width: `${Math.min(100, Math.max(15, (cand.score + 5) * 10))}%` }}
                                  />
                                </div>
                              )}

                              {/* Detailed Excerpt / Context */}
                              {cand.excerpt && (
                                <div className="text-[11px] font-sans text-zinc-300 leading-relaxed pt-1 bg-black/20 p-2.5 rounded-lg">
                                  <p className={isExpanded ? '' : 'line-clamp-2'}>
                                    {cand.excerpt}
                                  </p>
                                  {cand.excerpt.length > 120 && (
                                    <button
                                      type="button"
                                      onClick={() => toggleExcerpt(excKey)}
                                      className="mt-1 text-[10px] font-mono text-orange-400 hover:text-orange-300 underline block"
                                    >
                                      {isExpanded ? 'Collapse' : 'Show full detail'}
                                    </button>
                                  )}
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

/* ─────────────────────────────────────────────────────────────────────────────
   Main Judica ChatView Component
───────────────────────────────────────────────────────────────────────────── */
export default function ChatView({
  messages,
  streamingMessage,
  activeSteps,
  isSearching,
  isLoadingThread = false,
  onSendMessage,
  onOpenSources,
  yearFrom,
  yearTo,
  onYearChange
}) {
  const [input, setInput] = useState('');
  const [showFilters, setShowFilters] = useState(false);
  const [copiedKey, setCopiedKey] = useState(null);
  const endRef = useRef(null);
  const inputRef = useRef(null);

  const handleCopy = async (text, key) => {
    try {
      await navigator.clipboard.writeText(text || '');
      setCopiedKey(key);
      setTimeout(() => setCopiedKey(prev => (prev === key ? null : prev)), 2000);
    } catch {
      // Fallback ignored
    }
  };

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, streamingMessage, activeSteps]);

  const submit = (e) => {
    e?.preventDefault();
    if (!input.trim() || isSearching) return;
    onSendMessage(input.trim());
    setInput('');
  };

  return (
    <div className="flex-1 flex flex-col h-full bg-[#0a090d] overflow-hidden relative">
      {/* Messages Scroll Area */}
      <div className="flex-1 overflow-y-auto px-4 md:px-8 py-6 space-y-6">
        {isLoadingThread && messages.length === 0 ? (
          /* Instant Loading Skeleton when switching to an uncached thread */
          <div className="w-full max-w-5xl mx-auto space-y-6 animate-pulse pt-2">
            <div className="flex justify-end">
              <div className="h-12 w-72 rounded-2xl bg-[#1a1824] border border-white/[0.08]" />
            </div>
            <div className="p-6 rounded-2xl bg-[#14131c] border border-white/[0.08] space-y-4">
              <div className="flex items-center gap-3">
                <div className="w-8 h-8 rounded-xl bg-orange-950/50" />
                <div className="space-y-1.5">
                  <div className="h-3.5 w-44 rounded bg-white/[0.08]" />
                  <div className="h-2.5 w-56 rounded bg-white/[0.05]" />
                </div>
              </div>
              <div className="space-y-2.5 pt-2">
                <div className="h-3 w-full rounded bg-white/[0.06]" />
                <div className="h-3 w-11/12 rounded bg-white/[0.06]" />
                <div className="h-3 w-4/5 rounded bg-white/[0.05]" />
              </div>
            </div>
          </div>
        ) : messages.length === 0 && !streamingMessage && !isSearching ? (
          /* Central Merged Hero View */
          <div className="max-w-3xl mx-auto pt-24 pb-12 text-center flex flex-col items-center justify-center">
            {/* Emblem - merges into dark canvas */}
            <div className="inline-flex p-4 rounded-2xl bg-orange-950/40 text-orange-500 mb-5 border border-orange-500/10">
              <Scale className="w-10 h-10" />
            </div>

            <h1 className="font-serif font-extrabold text-2xl md:text-3xl tracking-widest text-white mb-2">
              JUDICA PRECEDENT INTELLIGENCE
            </h1>
            <p className="text-xs md:text-sm text-zinc-400 font-sans max-w-xl mx-auto leading-relaxed">
              Supreme Court of India Case Law Research & Legal Precedent Synthesis
            </p>
          </div>
        ) : (
          /* Active Chat Thread - balanced wide-reading layout */
          <div className="w-full max-w-5xl mx-auto space-y-8">
            {messages.map((msg, i) => (
              <div
                key={msg.id || i}
                className={`flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'}`}
              >
                {msg.role === 'user' ? (
                  /* User Bubble */
                  <div className="max-w-3xl bg-[#1a1824] border border-white/[0.11] rounded-2xl px-5 py-3.5 text-sm md:text-[15px] text-zinc-100 shadow-md shadow-black/20">
                    <p className="leading-relaxed font-sans">{msg.content}</p>
                    <div className="text-[10px] font-mono text-zinc-500 mt-1.5 text-right">
                      {new Date(msg.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                    </div>
                  </div>
                ) : (
                  /* Assistant Full-Width Reading Layout (no cramped card box) */
                  <div className="w-full space-y-5">
                    {/* Header */}
                    <div className="flex items-center justify-between pb-3 border-b border-white/[0.07]">
                      <div className="flex items-center gap-3">
                        <div className="p-2 rounded-xl bg-orange-950/60 text-orange-400">
                          <Scale className="w-4 h-4" />
                        </div>
                        <div>
                          <span className="font-serif font-bold text-sm tracking-wide text-white block">
                            Judicial Ratio Analysis
                          </span>
                          <span className="text-[10px] font-mono text-zinc-400 block">
                            Supreme Court of India Precedent Synthesis
                          </span>
                        </div>
                      </div>

                      {msg.sources && msg.sources.length > 0 && (
                        <button
                          onClick={() => onOpenSources(msg.sources)}
                          className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-orange-950/40 hover:bg-orange-950/70 text-orange-300 text-xs font-mono font-medium transition-all"
                        >
                          <BookOpen className="w-3.5 h-3.5" />
                          <span>{msg.sources.length} Cited Precedents</span>
                        </button>
                      )}
                    </div>

                    {/* Precedent Pipeline Execution Log with Multi-Level Transparency */}
                    {msg.steps && msg.steps.length > 0 && (
                      <PipelineTransparency steps={msg.steps} onOpenSources={onOpenSources} />
                    )}

                    {/* Rich Formatted Judicial Content using ReactMarkdown + remark-gfm */}
                    <div className="w-full text-zinc-200 text-sm md:text-[15px] leading-7 font-sans max-w-none">
                      <ReactMarkdown
                        remarkPlugins={[remarkGfm]}
                        components={markdownComponents}
                      >
                        {formatLegalMarkdown(msg.content)}
                      </ReactMarkdown>
                    </div>

                    {/* Precedent Citation Pills */}
                    {msg.sources && msg.sources.length > 0 && (
                      <div className="pt-2 flex flex-wrap gap-2">
                        {msg.sources.map((s, idx) => (
                          <button
                            key={idx}
                            onClick={() => onOpenSources(msg.sources)}
                            className="px-3 py-1.5 rounded-xl bg-[#1a1824] hover:bg-[#232030] border border-white/[0.09] text-[11px] text-zinc-300 hover:text-white flex items-center gap-2 transition-all"
                          >
                            <Scale className="w-3 h-3 text-orange-500" />
                            <span className="font-medium max-w-[260px] truncate">{s.case_name}</span>
                            <span className="font-mono text-[10px] text-orange-300 bg-orange-950/60 px-1.5 py-0.5 rounded">
                              {s.date || 'SC'}
                            </span>
                          </button>
                        ))}
                      </div>
                    )}

                    {/* End-of-Response Footer (clean subtle divider, mode label, timestamp & copy) */}
                    <div className="pt-3.5 mt-1 border-t border-white/[0.07] flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-zinc-500">
                      <div className="flex items-center gap-2">
                        <Scale className="w-3.5 h-3.5 text-orange-500/70 shrink-0" />
                        <span className="text-zinc-400">
                          {msg.sources && msg.sources.length > 0
                            ? `${msg.sources.length} Cited Precedents`
                            : 'Direct Strategic Counsel'}
                        </span>
                      </div>

                      <div className="flex items-center gap-3">
                        {msg.created_at && (
                          <span>
                            {new Date(msg.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                          </span>
                        )}
                        <button
                          type="button"
                          onClick={() => handleCopy(msg.content, msg.id || i)}
                          className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] text-zinc-300 hover:text-white transition-all"
                          title="Copy response"
                        >
                          {copiedKey === (msg.id || i) ? (
                            <>
                              <Check className="w-3 h-3 text-orange-400" />
                              <span className="text-orange-400">Copied</span>
                            </>
                          ) : (
                            <>
                              <Copy className="w-3 h-3" />
                              <span>Copy</span>
                            </>
                          )}
                        </button>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            ))}

            {/* In-Flight Streaming Content (full-width unboxed layout) */}
            {isSearching && (
              <div className="w-full space-y-4">
                {activeSteps.length > 0 && (
                  <PipelineTransparency steps={activeSteps} isLive={true} onOpenSources={onOpenSources} />
                )}

                <div className="w-full space-y-3">
                  <div className="flex items-center gap-2 text-orange-400 text-xs font-mono pb-2 border-b border-white/[0.07]">
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    <span>Synthesizing Legal Proposition & Holdings...</span>
                  </div>
                  <div className="w-full text-zinc-200 text-sm md:text-[15px] leading-7 font-sans max-w-none">
                    <ReactMarkdown
                      remarkPlugins={[remarkGfm]}
                      components={markdownComponents}
                    >
                      {formatLegalMarkdown(streamingMessage?.content || '')}
                    </ReactMarkdown>
                  </div>
                </div>
              </div>
            )}
            <div ref={endRef} />
          </div>
        )}
      </div>

      {/* Floating Bottom Composer without harsh border-t line */}
      <div className="bg-gradient-to-t from-[#0a090d] via-[#0a090d]/95 to-transparent pt-6 pb-5 px-4 md:px-8">
        <form onSubmit={submit} className="w-full max-w-5xl mx-auto space-y-2">
          {/* Timeline Filter Accordion */}
          {showFilters && (
            <div className="p-3 rounded-2xl bg-[#14131c] border border-white/[0.10] flex items-center justify-between gap-4 text-xs animate-fade-in">
              <span className="text-zinc-400 font-mono font-medium">Precedent Date Range:</span>
              <div className="flex items-center gap-3">
                <label className="flex items-center gap-1.5 text-zinc-300">
                  <span>From:</span>
                  <input
                    type="number"
                    min="2000"
                    max="2026"
                    value={yearFrom}
                    onChange={(e) => onYearChange(e.target.value, yearTo)}
                    className="w-16 px-2.5 py-1 bg-[#1a1824] border border-white/[0.10] rounded-lg font-mono text-zinc-200 outline-none focus:border-orange-500/40"
                  />
                </label>
                <label className="flex items-center gap-1.5 text-zinc-300">
                  <span>To:</span>
                  <input
                    type="number"
                    min="2000"
                    max="2026"
                    value={yearTo}
                    onChange={(e) => onYearChange(yearFrom, e.target.value)}
                    className="w-16 px-2.5 py-1 bg-[#1a1824] border border-white/[0.10] rounded-lg font-mono text-zinc-200 outline-none focus:border-orange-500/40"
                  />
                </label>
              </div>
            </div>
          )}

          {/* Floating Pill Input Box */}
          <div className="relative flex items-center bg-[#16151f] focus-within:bg-[#1a1824] border border-white/[0.12] focus-within:border-orange-500/45 rounded-2xl px-4 py-2 transition-all shadow-lg shadow-black/30">
            <textarea
              ref={inputRef}
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  submit();
                }
              }}
              placeholder="Ask a legal inquiry or research precedent ratios... (Enter ↵)"
              className="w-full bg-transparent text-zinc-100 placeholder-zinc-500 text-sm outline-none resize-none max-h-32 py-1.5 pr-20"
            />

            <div className="absolute right-2.5 flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setShowFilters(!showFilters)}
                className={`p-2 rounded-xl transition-all ${
                  showFilters ? 'bg-orange-950/60 text-orange-300' : 'text-zinc-500 hover:text-zinc-300'
                }`}
                title="Year Filter"
              >
                <SlidersHorizontal className="w-4 h-4" />
              </button>

              <button
                type="submit"
                disabled={!input.trim() || isSearching}
                className="p-2.5 rounded-xl bg-orange-600 hover:bg-orange-500 text-white disabled:opacity-30 transition-all shadow-sm"
              >
                <Send className="w-4 h-4" />
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
