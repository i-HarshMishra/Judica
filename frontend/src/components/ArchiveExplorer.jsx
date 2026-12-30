import React, { useState, useEffect, useRef } from 'react';
import { 
  Search, Calendar, FileText, Scale, ChevronLeft, ChevronRight, 
  Copy, Check, BookOpen, Loader2, ChevronDown, Sliders
} from 'lucide-react';
import { fetchArchive } from '../services/api';

const YEARS = ['All Years', ...Array.from({ length: 27 }, (_, i) => String(2026 - i))];

export default function ArchiveExplorer({ onSendToChat }) {
  const [query, setQuery] = useState('');
  const [year, setYear] = useState('All Years');
  const [limit] = useState(25);
  const [offset, setOffset] = useState(0);
  const [results, setResults] = useState([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  const [selected, setSelected] = useState(null);
  const [copied, setCopied] = useState(false);

  // Jump to Page & Year Slider Dropdown state
  const [inputPage, setInputPage] = useState('1');
  const [showYearDropdown, setShowYearDropdown] = useState(false);
  const [tempYear, setTempYear] = useState('All Years');
  const yearDropdownRef = useRef(null);

  // Close year dropdown on outside click
  useEffect(() => {
    function handleClickOutside(event) {
      if (yearDropdownRef.current && !yearDropdownRef.current.contains(event.target)) {
        setShowYearDropdown(false);
      }
    }
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  // Sync tempYear when dropdown opens or year changes
  useEffect(() => {
    setTempYear(year);
  }, [year]);

  const search = async (off = 0) => {
    setLoading(true);
    try {
      const r = await fetchArchive(query, year === 'All Years' ? '' : year, limit, off);
      setResults(r.results || []);
      setTotal(r.total || 0);
      setOffset(off);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    search(0);
  }, [year]);

  const pages = Math.ceil(total / limit) || 1;
  const page = Math.floor(offset / limit) + 1;

  // Sync jump input when page changes
  useEffect(() => {
    setInputPage(String(page));
  }, [page]);

  const copyCite = (c) => {
    navigator.clipboard.writeText(`${c.case_name} (${c.date || 'SC'}), Supreme Court of India.`);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="flex-1 flex flex-col h-full overflow-hidden bg-transparent">
      {/* Seamless Search Bar */}
      <div className="px-6 py-4">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center gap-3">
          <div className="flex items-center gap-2 shrink-0">
            <BookOpen className="w-4 h-4 text-orange-500" />
            <span className="font-serif text-sm font-bold text-white">Precedent Archive</span>
            <span className="text-[10px] font-mono text-zinc-400 bg-white/[0.04] px-2.5 py-0.5 rounded-full">
              {total.toLocaleString()} records
            </span>
          </div>

          <form onSubmit={(e) => { e.preventDefault(); search(0); }} className="flex-1 flex items-center gap-2 w-full">
            <div className="relative flex-1">
              <Search className="w-3.5 h-3.5 text-zinc-500 absolute left-3.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search judgment title, parties, or citations..."
                className="w-full pl-10 pr-3 py-2 bg-white/[0.03] focus:bg-white/[0.06] rounded-xl text-xs text-zinc-100 placeholder-zinc-500 outline-none transition-all"
              />
            </div>

            {/* Year Filter with Slider Dropdown (2000-2026) */}
            <div className="relative min-w-[150px]" ref={yearDropdownRef}>
              <button
                type="button"
                onClick={() => {
                  if (!showYearDropdown) {
                    setTempYear(year);
                  }
                  setShowYearDropdown(!showYearDropdown);
                }}
                className={`w-full px-3.5 py-2 rounded-xl text-xs font-mono flex items-center justify-between gap-2 transition-all border ${
                  year !== 'All Years'
                    ? 'bg-orange-950/60 text-orange-300 border-orange-500/40 shadow-sm'
                    : 'bg-white/[0.03] hover:bg-white/[0.06] text-zinc-300 border-white/[0.06]'
                }`}
              >
                <div className="flex items-center gap-2 truncate">
                  <Calendar className="w-3.5 h-3.5 text-orange-500 shrink-0" />
                  <span className="truncate">{year === 'All Years' ? 'All Years (2000–2026)' : `Year: ${year}`}</span>
                </div>
                <ChevronDown className={`w-3.5 h-3.5 text-zinc-400 shrink-0 transition-transform ${showYearDropdown ? 'rotate-180' : ''}`} />
              </button>

              {showYearDropdown && (
                <div className="absolute right-0 top-full mt-2 w-80 p-4 rounded-2xl bg-[#141318] border border-white/[0.1] shadow-2xl z-50 space-y-3.5 animate-fade-in">
                  <div className="flex items-center justify-between border-b border-white/[0.06] pb-2.5">
                    <div className="flex items-center gap-1.5">
                      <Sliders className="w-3.5 h-3.5 text-orange-500" />
                      <span className="text-xs font-mono text-zinc-200 font-bold">
                        Year Filter (2000–2026)
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => setTempYear('All Years')}
                      className={`px-2.5 py-1 rounded-lg text-[10px] font-mono transition-all ${
                        tempYear === 'All Years'
                          ? 'bg-orange-600 text-white font-bold shadow-sm'
                          : 'bg-white/[0.04] text-zinc-400 hover:text-white'
                      }`}
                    >
                      All Years
                    </button>
                  </div>

                  {/* Interactive Slider */}
                  <div className="space-y-2 bg-white/[0.02] p-3 rounded-xl border border-white/[0.04]">
                    <div className="flex items-center justify-between text-xs font-mono">
                      <span className="text-zinc-500 text-[10px]">2000</span>
                      <div className="flex items-center gap-1.5 bg-orange-950/70 border border-orange-500/30 px-3 py-1 rounded-lg">
                        <span className="text-[10px] text-zinc-400 uppercase">Year:</span>
                        <span className="text-orange-400 font-bold text-sm font-mono">
                          {tempYear}
                        </span>
                      </div>
                      <span className="text-zinc-500 text-[10px]">2026</span>
                    </div>

                    <input
                      type="range"
                      min="2000"
                      max="2026"
                      step="1"
                      value={tempYear === 'All Years' ? '2026' : tempYear}
                      onChange={(e) => setTempYear(e.target.value)}
                      className="w-full accent-orange-500 cursor-pointer h-2 bg-white/[0.08] rounded-lg outline-none"
                    />
                    <div className="flex justify-between text-[9px] font-mono text-zinc-500 px-1">
                      <span>2000</span>
                      <span>2005</span>
                      <span>2010</span>
                      <span>2015</span>
                      <span>2020</span>
                      <span>2026</span>
                    </div>
                  </div>

                  {/* Quick Milestone Decade Buttons */}
                  <div>
                    <span className="text-[10px] font-mono text-zinc-500 block mb-1.5 uppercase tracking-wider">
                      Quick Milestones:
                    </span>
                    <div className="grid grid-cols-4 gap-1.5">
                      {['2000', '2005', '2010', '2015', '2018', '2020', '2024', '2026'].map((y) => (
                        <button
                          key={y}
                          type="button"
                          onClick={() => setTempYear(y)}
                          className={`py-1.5 rounded-lg text-[10px] font-mono transition-all text-center ${
                            tempYear === y
                              ? 'bg-orange-600 text-white font-bold shadow-sm'
                              : 'bg-white/[0.03] hover:bg-white/[0.07] text-zinc-400 hover:text-zinc-200'
                          }`}
                        >
                          {y}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Apply / Cancel Footer Actions */}
                  <div className="flex items-center gap-2 pt-2 border-t border-white/[0.06]">
                    <button
                      type="button"
                      onClick={() => setShowYearDropdown(false)}
                      className="flex-1 py-2 rounded-xl text-xs font-medium text-zinc-400 hover:text-zinc-200 bg-white/[0.03] hover:bg-white/[0.06] transition-all"
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setYear(tempYear);
                        setShowYearDropdown(false);
                      }}
                      className="flex-1 py-2 rounded-xl text-xs font-semibold text-white bg-orange-600 hover:bg-orange-500 transition-all shadow-md flex items-center justify-center gap-1.5"
                    >
                      <span>Apply {tempYear === 'All Years' ? 'All' : `(${tempYear})`}</span>
                    </button>
                  </div>
                </div>
              )}
            </div>

            <button
              type="submit"
              disabled={loading}
              className="px-4 py-2 bg-orange-600 hover:bg-orange-500 text-white rounded-xl text-xs font-semibold flex items-center gap-2 transition-all disabled:opacity-40 shadow-sm"
            >
              {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Search className="w-3.5 h-3.5" />}
              Search
            </button>
          </form>
        </div>
      </div>

      {/* Main Results and Drawer */}
      <div className="flex-1 flex overflow-hidden">
        {/* Cases List */}
        <div className="flex-1 overflow-y-auto px-6 py-2">
          <div className="max-w-7xl mx-auto space-y-2">
            {loading ? (
              <div className="py-24 text-center">
                <Loader2 className="w-6 h-6 text-orange-500 animate-spin mx-auto mb-2" />
                <p className="text-xs text-zinc-400">Searching precedent archive...</p>
              </div>
            ) : results.length === 0 ? (
              <div className="py-20 text-center rounded-2xl bg-white/[0.02] text-xs text-zinc-400">
                No judgments found matching query.
              </div>
            ) : (
              results.map((c, i) => (
                <div
                  key={i}
                  onClick={() => setSelected(c)}
                  className={`p-4 rounded-2xl cursor-pointer transition-all flex flex-col md:flex-row md:items-center justify-between gap-3 ${
                    selected?.case_name === c.case_name
                      ? 'bg-orange-950/30 border border-orange-500/30'
                      : 'bg-white/[0.02] hover:bg-white/[0.045]'
                  }`}
                >
                  <div className="space-y-1 flex-1 min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="px-2 py-0.5 rounded-md text-[10px] font-mono font-bold bg-orange-950/70 text-orange-300 border border-orange-500/20">
                        {c.date || 'SC'}
                      </span>
                      <span className="text-[11px] text-zinc-400">
                        {c.court || 'Supreme Court of India'}
                      </span>
                    </div>
                    <h3 className="text-xs font-semibold text-white line-clamp-1 hover:text-orange-400 transition-colors">
                      {c.case_name}
                    </h3>
                    <p className="text-[11px] text-zinc-400 line-clamp-2 leading-relaxed">
                      {c.summary}
                    </p>
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        copyCite(c);
                      }}
                      title="Copy Citation"
                      className="p-2 rounded-xl bg-white/[0.03] hover:bg-white/[0.06] text-zinc-400 hover:text-white transition-all text-xs flex items-center gap-1"
                    >
                      {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                    </button>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        setSelected(c);
                      }}
                      className="px-3 py-1.5 rounded-xl bg-white/[0.04] hover:bg-white/[0.08] text-zinc-200 text-xs font-semibold transition-all"
                    >
                      Inspect
                    </button>
                  </div>
                </div>
              ))
            )}

            {/* Pagination with Jump-to-Page Input */}
            {total > limit && (
              <div className="pt-4 pb-8 flex items-center justify-between text-xs text-zinc-400">
                <span>
                  {offset + 1}–{Math.min(offset + limit, total)} of <span className="text-zinc-200 font-mono">{total.toLocaleString()}</span> precedents
                </span>
                <div className="flex items-center gap-2">
                  <button
                    disabled={offset === 0 || loading}
                    onClick={() => search(Math.max(0, offset - limit))}
                    className="px-3 py-1.5 rounded-xl bg-white/[0.03] hover:bg-white/[0.06] disabled:opacity-30 transition-all flex items-center gap-1 text-xs"
                  >
                    <ChevronLeft className="w-3.5 h-3.5" /> Prev
                  </button>

                  <form
                    onSubmit={(e) => {
                      e.preventDefault();
                      const p = parseInt(inputPage, 10);
                      if (!isNaN(p) && p >= 1 && p <= pages) {
                        search((p - 1) * limit);
                      } else {
                        setInputPage(String(page));
                      }
                    }}
                    className="flex items-center gap-1.5 px-2 py-0.5 rounded-xl bg-white/[0.02]"
                  >
                    <span className="text-zinc-500 text-[11px] font-mono">Page</span>
                    <input
                      type="number"
                      min="1"
                      max={pages}
                      value={inputPage}
                      onChange={(e) => setInputPage(e.target.value)}
                      onBlur={() => {
                        const p = parseInt(inputPage, 10);
                        if (!isNaN(p) && p >= 1 && p <= pages && p !== page) {
                          search((p - 1) * limit);
                        } else {
                          setInputPage(String(page));
                        }
                      }}
                      className="w-12 px-1.5 py-1 bg-white/[0.05] border border-white/[0.1] focus:border-orange-500/60 rounded-lg text-center font-mono text-xs text-orange-400 outline-none transition-all"
                    />
                    <span className="text-zinc-400 font-mono text-xs">/ {pages}</span>
                  </form>

                  <button
                    disabled={offset + limit >= total || loading}
                    onClick={() => search(offset + limit)}
                    className="px-3 py-1.5 rounded-xl bg-white/[0.03] hover:bg-white/[0.06] disabled:opacity-30 transition-all flex items-center gap-1 text-xs"
                  >
                    Next <ChevronRight className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Selected Precedent Drawer */}
        {selected && (
          <div className="w-96 bg-[#13121a] border-l border-white/[0.08] p-6 flex flex-col shrink-0 overflow-y-auto animate-fade-in">
            <div className="flex items-center justify-between pb-3 mb-3">
              <span className="text-[10px] font-mono font-bold text-orange-400 uppercase tracking-wider">
                Precedent Dossier
              </span>
              <button
                onClick={() => setSelected(null)}
                className="text-zinc-400 hover:text-white text-xs p-1 rounded-lg hover:bg-white/[0.04]"
              >
                ✕
              </button>
            </div>

            <span className="px-2.5 py-0.5 rounded-md text-[10px] font-mono font-bold bg-orange-950/70 text-orange-300 border border-orange-500/20 inline-block mb-2 w-fit">
              DECIDED {selected.date || 'YEAR UNLISTED'}
            </span>
            <h2 className="font-serif text-base font-bold text-white mb-1 leading-snug">
              {selected.case_name}
            </h2>
            <p className="text-[11px] text-zinc-400 mb-4">
              {selected.court || 'Supreme Court of India'}
            </p>

            <div className="p-4 rounded-2xl bg-white/[0.025] text-xs text-zinc-300 leading-relaxed mb-4 flex-1 overflow-y-auto">
              {selected.summary}
            </div>

            {selected.source_file && (
              <p className="text-[10px] text-zinc-500 font-mono mb-4 truncate flex items-center gap-2">
                <FileText className="w-3.5 h-3.5 text-orange-500" />
                {selected.source_file}
              </p>
            )}

            <div className="space-y-2 pt-2">
              <button
                onClick={() => copyCite(selected)}
                className="w-full py-2.5 rounded-xl bg-white/[0.03] hover:bg-white/[0.06] text-xs text-zinc-200 hover:text-white flex items-center justify-center gap-2 transition-all"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                Copy Formal Citation
              </button>

              {onSendToChat && (
                <button
                  onClick={() => onSendToChat(`What is the core judicial ratio and binding principle in "${selected.case_name}"?`)}
                  className="w-full py-2.5 rounded-xl bg-orange-600 hover:bg-orange-500 text-xs font-semibold text-white transition-all shadow-sm"
                >
                  Analyze Case in Assistant
                </button>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
