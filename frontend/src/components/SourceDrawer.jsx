import React from 'react';
import { X, BookOpen, Calendar, Building, Copy, Check } from 'lucide-react';

export default function SourceDrawer({ sources, open, onClose }) {
  const [copiedId, setCopiedId] = React.useState(null);

  if (!open || !sources?.length) return null;

  const copy = async (id, text) => {
    try {
      await navigator.clipboard.writeText(text || '');
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1500);
    } catch {
      // Clipboard write unavailable
    }
  };

  return (
    <div className="w-80 md:w-96 bg-[#13121a] border-l border-white/[0.08] flex flex-col h-full shrink-0 z-20 animate-fade-in">
      {/* Header */}
      <div className="p-4 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <BookOpen className="w-4 h-4 text-orange-500" />
          <h2 className="font-serif font-bold text-sm tracking-wide text-white">
            Precedent Citations ({sources.length})
          </h2>
        </div>
        <button
          onClick={onClose}
          className="p-1.5 rounded-lg text-zinc-400 hover:text-white hover:bg-white/[0.04] transition-all"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Sources List */}
      <div className="flex-1 overflow-y-auto px-4 pb-4 space-y-3">
        {sources.map((src, i) => (
          <div
            key={src.id || i}
            className="p-4 rounded-2xl bg-[#1a1824] hover:bg-[#211f2e] border border-white/[0.09] transition-all"
          >
            {/* Rank & Score Tag */}
            <div className="flex items-center justify-between mb-2">
              <span className="px-2.5 py-0.5 rounded-md text-[10px] font-mono font-bold bg-orange-950/70 text-orange-300 border border-orange-500/20">
                Rank #{i + 1}
              </span>
              {src.score != null && (
                <span className="text-[10px] font-mono text-emerald-400 bg-white/[0.03] px-2 py-0.5 rounded-md">
                  Score: {Number(src.score).toFixed(4)}
                </span>
              )}
            </div>

            {/* Case Title */}
            <h3 className="font-serif font-bold text-sm text-white leading-snug mb-1.5 hover:text-orange-400 transition-colors">
              {src.case_name}
            </h3>

            {/* Metadata Chips */}
            <div className="flex items-center gap-2 text-[10px] text-zinc-400 mb-2.5">
              <span>{src.court || 'Supreme Court of India'}</span>
              <span>•</span>
              <span className="font-mono text-orange-400">{src.date || 'SC'}</span>
            </div>

            {/* Summary */}
            {src.summary && src.summary !== 'No summary in metadata.' && (
              <p className="text-[11px] text-zinc-300 italic pl-2 mb-2.5 line-clamp-2">
                "{src.summary}"
              </p>
            )}

            {/* Excerpt */}
            {src.excerpt && (
              <div className="bg-[#111018] border border-white/[0.07] rounded-xl p-3 text-[11px] text-zinc-400 font-sans leading-relaxed relative">
                <div className="text-[9px] font-mono uppercase tracking-wider text-zinc-500 mb-1 flex items-center justify-between">
                  <span>Verifiable Judicial Record</span>
                  <button
                    onClick={() => copy(src.id, src.excerpt)}
                    className="hover:text-white transition-colors"
                  >
                    {copiedId === src.id ? (
                      <Check className="w-3 h-3 text-emerald-400" />
                    ) : (
                      <Copy className="w-3 h-3 text-zinc-400" />
                    )}
                  </button>
                </div>
                <p className="line-clamp-4 font-mono text-[10px] text-zinc-400 leading-normal">
                  {src.excerpt}
                </p>
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
