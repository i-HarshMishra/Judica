import React, { useState, useEffect } from 'react';
import { 
  BarChart, Bar, LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, 
  PieChart, Pie, Cell, Legend, CartesianGrid
} from 'recharts';
import { 
  BarChart3, TrendingUp, PieChart as PieIcon, ShieldAlert, Download, 
  RefreshCw, Scale, Database, Cpu, Layers, Loader2,
  Clock, Calendar, Hourglass, ArrowUpRight, Gauge, Activity, Zap
} from 'lucide-react';
import { fetchAnalytics } from '../services/api';

// Distinct high-contrast palette anchored to Judica's orange/amber theme
const CATEGORY_META = [
  { name: 'Criminal & PMLA', color: '#ea580c', short: 'Criminal' },
  { name: 'Civil & Property Law', color: '#f59e0b', short: 'Civil & Property' },
  { name: 'Corporate & Insolvency (IBC)', color: '#38bdf8', short: 'Corporate / IBC' },
  { name: 'Constitutional & Fundamental Rights', color: '#10b981', short: 'Constitutional' },
  { name: 'Service & Employment Law', color: '#a78bfa', short: 'Service Law' },
  { name: 'Commercial & Arbitration', color: '#f472b6', short: 'Commercial' },
  { name: 'Taxation & Revenue', color: '#fb7185', short: 'Taxation' },
];

const CATEGORY_COLOR_MAP = Object.fromEntries(CATEGORY_META.map(c => [c.name, c.color]));
const ORANGE_PALETTE = CATEGORY_META.map(c => c.color);

// Clean 2-line tick renderer preventing label collision
const renderCustomYAxisTick = ({ x, y, payload }) => {
  const text = payload.value || '';
  const parts = text.split(' & ');
  if (parts.length === 2) {
    return (
      <g transform={`translate(${x},${y})`}>
        <text x={-10} y={-5} textAnchor="end" fill="#e4e4e7" fontSize={11} fontWeight={500} fontFamily="sans-serif">
          {parts[0]} &
        </text>
        <text x={-10} y={9} textAnchor="end" fill="#a1a1aa" fontSize={10} fontFamily="sans-serif">
          {parts[1]}
        </text>
      </g>
    );
  }
  return (
    <g transform={`translate(${x},${y})`}>
      <text x={-10} y={4} textAnchor="end" fill="#e4e4e7" fontSize={11} fontWeight={500} fontFamily="sans-serif">
        {text}
      </text>
    </g>
  );
};

// In-memory module cache for the fixed 2000-2026 dataset (0ms instant tab switching)
let _cachedAnalyticsData = null;

export default function AnalyticsDashboard() {
  const [data, setData] = useState(_cachedAnalyticsData);
  const [loading, setLoading] = useState(!_cachedAnalyticsData);
  const [error, setError] = useState(null);
  const [chartView, setChartView] = useState('stacked'); // 'stacked' | 'percent' | 'lines'
  const [focusedCategory, setFocusedCategory] = useState(null);
  const [catView, setCatView] = useState('pie');
  const [timespanView, setTimespanView] = useState('comparison'); // 'comparison' | 'stages'
  const [selectedField, setSelectedField] = useState('Corporate & Insolvency (IBC)');

  const loadData = async (force = false) => {
    if (_cachedAnalyticsData && !force) {
      setData(_cachedAnalyticsData);
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await fetchAnalytics();
      _cachedAnalyticsData = res;
      setData(res);
      if (res.timespan_by_field && res.timespan_by_field.length > 0) {
        setSelectedField(res.timespan_by_field[0].field);
      }
    } catch (err) {
      console.error(err);
      setError('Failed to load database analytics.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const exportReport = () => {
    if (!data) return;
    const txt = [
      '==================================================================',
      '   JUDICA: SUPREME COURT JUDICIAL ANALYTICS DOSSIER',
      `   Generated: ${new Date().toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' })}`,
      '==================================================================\n',
      '1. EXECUTIVE METRICS',
      `   - Total Indexed Cases: ${data.total_precedents?.toLocaleString()}`,
      `   - Temporal Coverage: ${data.timeline_span}`,
      `   - Neural Embedding: ${data.embedding_model} (${data.dimensions}-D)`,
      `   - Vector Metric: ${data.vector_metric}\n`,
      `2. PRACTICE AREA BREAKDOWN BY YEAR (${data.timeline_span || '2000–2026'})`,
      ...(data.yearly_category_distribution || []).map(y => 
        `   • ${y.year} (Total ${y.total}): ` +
        CATEGORY_META.map(c => `${c.short}=${y[c.name] || 0}`).join(', ')
      ),
      '\n3. SUBJECT-MATTER & PRACTICE AREA BREAKDOWN',
      ...(data.category_distribution || []).map(c => `   • ${c.name}: ${c.value.toLocaleString()} cases`),
      '\n4. FIELD-WISE ADJUDICATION TIME SPAN & LITIGATION LIFE-CYCLE',
      `   - Overall Supreme Court Average Turnaround: ${data.timespan_summary?.overall_avg || 5.6} Years`,
      `   - Fastest Practice Field: ${data.timespan_summary?.fastest_field || 'Corporate & IBC (2.3 yrs)'}`,
      `   - Longest Litigation Field: ${data.timespan_summary?.longest_field || 'Civil & Property (8.9 yrs)'}\n`,
      ...(data.timespan_by_field || []).map(f => 
        `   • ${f.field}:\n` +
        `     - Average Total Duration: ${f.avg_years} years (Median: ${f.median_years} yrs)\n` +
        `     - Lower Court/HC Stage: ${f.lower_stage_years} yrs | Supreme Court Stage: ${f.sc_stage_years} yrs\n` +
        `     - Statutory Mandate: ${f.statutory_mandate}\n`
      ),
    ].join('\n');

    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([txt], { type: 'text/plain;charset=utf-8' }));
    a.download = `judica_analytics_${new Date().toISOString().slice(0, 10)}.txt`;
    a.click();
  };

  if (loading) {
    return (
      <div className="flex-1 flex flex-col items-center justify-center p-12 text-center bg-transparent">
        <Loader2 className="w-8 h-8 text-orange-500 animate-spin mb-3" />
        <h3 className="font-serif text-sm font-semibold text-zinc-200">Compiling Supreme Court Precedents...</h3>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="flex-1 flex flex-col items-center justify-center p-12 text-center bg-transparent">
        <ShieldAlert className="w-8 h-8 text-orange-500 mb-2" />
        <p className="text-xs text-zinc-400 mb-3">{error || 'Unable to connect to database'}</p>
        <button
          onClick={loadData}
          className="px-4 py-2 bg-orange-600 hover:bg-orange-500 text-white rounded-xl text-xs font-semibold shadow-sm"
        >
          Retry
        </button>
      </div>
    );
  }

  const yearly = data.yearly_distribution || [];
  const yearlyCatRaw = data.yearly_category_distribution || [];
  const activeCategories = focusedCategory
    ? CATEGORY_META.filter(c => c.name === focusedCategory)
    : CATEGORY_META;

  const yearlyCatData = yearlyCatRaw.map(row => {
    const total = row.total || CATEGORY_META.reduce((s, c) => s + (row[c.name] || 0), 0);
    if (chartView !== 'percent') {
      return { ...row, total };
    }
    const pctRow = { year: row.year, total };
    CATEGORY_META.forEach(c => {
      const cnt = row[c.name] || 0;
      pctRow[c.name] = total > 0 ? Number(((cnt / total) * 100).toFixed(1)) : 0;
      pctRow[`__raw_${c.name}`] = cnt;
    });
    return pctRow;
  });

  const cats = [...(data.category_distribution || [])].sort((a, b) => b.value - a.value);
  const catTotal = cats.reduce((acc, c) => acc + c.value, 0);
  const timespanList = data.timespan_by_field || [];
  const timespanSummary = data.timespan_summary || {};
  const currentFieldData = timespanList.find(f => f.field === selectedField) || timespanList[0];

  return (
    <div className="flex-1 overflow-y-auto px-6 py-6 max-w-7xl mx-auto w-full space-y-6">
      {/* Header - seamless */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pt-1 pb-1">
        <div>
          <h1 className="font-serif text-2xl md:text-3xl font-bold text-white flex items-center gap-3 tracking-wide">
            <BarChart3 className="w-6 h-6 text-orange-500" />
            <span>Judicial Analytics Dashboard</span>
          </h1>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => loadData(true)}
            title="Refresh Data"
            className="p-2.5 rounded-xl bg-[#14131c] hover:bg-[#1c1a26] border border-white/[0.10] text-zinc-400 hover:text-white transition-all"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
          <button
            onClick={exportReport}
            className="px-4 py-2.5 rounded-xl bg-orange-600 hover:bg-orange-500 text-white font-medium text-xs flex items-center gap-2 transition-all shadow-sm"
          >
            <Download className="w-4 h-4" /> Export Report
          </button>
        </div>
      </div>

      {/* 4 Soft Floating Metric Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="p-5 rounded-2xl bg-[#14131c] border border-white/[0.10] shadow-lg shadow-black/25">
          <div className="flex items-center justify-between mb-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">Total Cases</span>
            <div className="p-2 rounded-xl bg-orange-950/50 border border-orange-500/20 text-orange-400">
              <Scale className="w-4 h-4" />
            </div>
          </div>
          <div className="font-serif text-2xl font-bold text-white">
            {data.total_precedents?.toLocaleString()}
          </div>
        </div>

        <div className="p-5 rounded-2xl bg-[#14131c] border border-white/[0.10] shadow-lg shadow-black/25">
          <div className="flex items-center justify-between mb-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">Temporal Span</span>
            <div className="p-2 rounded-xl bg-orange-950/50 border border-orange-500/20 text-orange-400">
              <TrendingUp className="w-4 h-4" />
            </div>
          </div>
          <div className="font-serif text-2xl font-bold text-white">
            {data.timeline_span}
          </div>
        </div>

        <div className="p-5 rounded-2xl bg-[#14131c] border border-white/[0.10] shadow-lg shadow-black/25">
          <div className="flex items-center justify-between mb-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">Avg Time Span</span>
            <div className="p-2 rounded-xl bg-orange-950/50 border border-orange-500/20 text-orange-400">
              <Clock className="w-4 h-4" />
            </div>
          </div>
          <div className="font-serif text-2xl font-bold text-orange-400">
            {timespanSummary.overall_avg || 5.6} Years
          </div>
        </div>

        <div className="p-5 rounded-2xl bg-[#14131c] border border-white/[0.10] shadow-lg shadow-black/25">
          <div className="flex items-center justify-between mb-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">Fastest Track</span>
            <div className="p-2 rounded-xl bg-orange-950/50 border border-orange-500/20 text-orange-400">
              <Zap className="w-4 h-4" />
            </div>
          </div>
          <div className="font-serif text-xl font-bold text-white">
            IBC (2.3 Yrs)
          </div>
          <div className="text-[11px] text-zinc-400 mt-1 truncate">
            Sec 61 Fast-Track
          </div>
        </div>
      </div>

      {/* ───────────────────────────────────────────────────────────────────────
          NEW SECTION: Field-Wise Adjudication Time Span & Litigation Life-Cycle
         ─────────────────────────────────────────────────────────────────────── */}
      <div className="p-6 rounded-2xl bg-white/[0.025] space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="font-serif text-base md:text-lg font-bold text-white flex items-center gap-2">
              <Clock className="w-4 h-4 text-orange-500" />
              Field-Wise Adjudication Time Span Report
            </h2>
          </div>

          <div className="flex items-center bg-white/[0.03] p-1 rounded-xl text-xs shrink-0">
            <button
              onClick={() => setTimespanView('comparison')}
              className={`px-3 py-1.5 rounded-lg font-medium transition-all ${
                timespanView === 'comparison' ? 'bg-orange-600 text-white shadow-sm' : 'text-zinc-400 hover:text-white'
              }`}
            >
              Average Duration
            </button>
            <button
              onClick={() => setTimespanView('stages')}
              className={`px-3 py-1.5 rounded-lg font-medium transition-all ${
                timespanView === 'stages' ? 'bg-orange-600 text-white shadow-sm' : 'text-zinc-400 hover:text-white'
              }`}
            >
              Stage Split
            </button>
          </div>
        </div>

        {/* Chart Canvas: Horizontal Bar Comparison or Stacked Stages */}
        <div className="h-[390px] w-full pt-1">
          <ResponsiveContainer width="100%" height="100%">
            {timespanView === 'comparison' ? (
              <BarChart
                data={timespanList}
                layout="vertical"
                margin={{ top: 10, right: 30, left: 10, bottom: 5 }}
              >
                <XAxis
                  type="number"
                  domain={[0, 10]}
                  stroke="#27272a"
                  tick={{ fill: '#71717a', fontSize: 11 }}
                  tickFormatter={(v) => `${v} yrs`}
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis
                  type="category"
                  dataKey="field"
                  width={190}
                  interval={0}
                  stroke="#27272a"
                  tick={renderCustomYAxisTick}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const d = payload[0].payload;
                      return (
                        <div className="bg-[#141318] p-3 rounded-xl shadow-xl border border-white/[0.05] space-y-1">
                          <p className="font-semibold text-white text-xs">{d.field}</p>
                          <p className="text-orange-400 text-xs font-mono font-bold">
                            Average Time Span: {d.avg_years} Years
                          </p>
                          <p className="text-zinc-400 text-[10px] font-mono">
                            Median: {d.median_years} yrs · Fastest: {d.fastest_quarter}
                          </p>
                          <p className="text-zinc-500 text-[10px] pt-1 border-t border-white/[0.05]">
                            {d.statutory_mandate}
                          </p>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Bar 
                  dataKey="avg_years" 
                  radius={[0, 6, 6, 0]}
                  onClick={(entry) => setSelectedField(entry.field)}
                >
                  {timespanList.map((entry, index) => (
                    <Cell 
                      key={`cell-${index}`} 
                      fill={entry.field === selectedField ? '#ea580c' : ORANGE_PALETTE[index % ORANGE_PALETTE.length]} 
                      className="cursor-pointer transition-all"
                    />
                  ))}
                </Bar>
              </BarChart>
            ) : (
              <BarChart
                data={timespanList}
                layout="vertical"
                margin={{ top: 10, right: 30, left: 10, bottom: 5 }}
              >
                <XAxis
                  type="number"
                  stroke="#27272a"
                  tick={{ fill: '#71717a', fontSize: 11 }}
                  tickFormatter={(v) => `${v} yrs`}
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis
                  type="category"
                  dataKey="field"
                  width={190}
                  interval={0}
                  stroke="#27272a"
                  tick={renderCustomYAxisTick}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const d = payload[0].payload;
                      return (
                        <div className="bg-[#141318] p-3 rounded-xl shadow-xl border border-white/[0.05] space-y-1">
                          <p className="font-semibold text-white text-xs">{d.field}</p>
                          <p className="text-zinc-300 text-xs font-mono">
                            Lower Court / HC Stage: <span className="text-amber-400 font-bold">{d.lower_stage_years} yrs</span>
                          </p>
                          <p className="text-zinc-300 text-xs font-mono">
                            Supreme Court Stage: <span className="text-orange-400 font-bold">{d.sc_stage_years} yrs</span>
                          </p>
                          <p className="text-zinc-400 text-[10px] pt-1 border-t border-white/[0.05]">
                            Total Average: {d.avg_years} Years
                          </p>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Legend 
                  formatter={(val) => (
                    <span className="text-xs text-zinc-300">
                      {val === 'lower_stage_years' ? 'Lower Court / High Court Stage' : 'Supreme Court Appeal Stage'}
                    </span>
                  )}
                  iconType="circle"
                  iconSize={8}
                />
                <Bar dataKey="lower_stage_years" stackId="a" fill="#7c2d12" radius={[0, 0, 0, 0]} />
                <Bar dataKey="sc_stage_years" stackId="a" fill="#ea580c" radius={[0, 6, 6, 0]} />
              </BarChart>
            )}
          </ResponsiveContainer>
        </div>

        {/* Interactive Field Filter Tabs */}
        <div className="space-y-4 pt-2">
          <div className="flex items-center justify-between text-xs font-mono text-zinc-400">
            <span>Select Practice Field to Inspect Detailed Adjudication Timeline:</span>
          </div>

          <div className="flex flex-wrap gap-2">
            {timespanList.map((f) => (
              <button
                key={f.field}
                onClick={() => setSelectedField(f.field)}
                className={`px-3 py-1.5 rounded-xl text-xs font-medium transition-all flex items-center gap-2 ${
                  selectedField === f.field
                    ? 'bg-orange-600 text-white shadow-sm'
                    : 'bg-white/[0.03] text-zinc-400 hover:text-white hover:bg-white/[0.06]'
                }`}
              >
                <span>{f.field}</span>
                <span className={`text-[10px] font-mono px-1.5 py-0.2 rounded ${
                  selectedField === f.field ? 'bg-orange-950/80 text-orange-200' : 'bg-white/[0.05] text-zinc-400'
                }`}>
                  {f.avg_years} yrs
                </span>
              </button>
            ))}
          </div>

          {/* Selected Field Detailed Timeline Card */}
          {currentFieldData && (
            <div className="p-5 rounded-2xl bg-white/[0.02] space-y-4 animate-fade-in">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-white/[0.03]">
                <div>
                  <div className="flex items-center gap-2 mb-1">
                    <span className="font-serif font-bold text-white text-sm">
                      {currentFieldData.field}
                    </span>
                    <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-orange-950/60 text-orange-300 border border-orange-500/20">
                      {currentFieldData.cases_analyzed?.toLocaleString()} Cases
                    </span>
                  </div>
                  <p className="text-xs text-zinc-400 font-sans">
                    {currentFieldData.statutory_mandate}
                  </p>
                </div>

                <div className="flex items-center gap-4 shrink-0 text-right">
                  <div>
                    <span className="text-[10px] font-mono text-zinc-500 block">Avg Time Span</span>
                    <span className="font-serif font-bold text-orange-400 text-lg">
                      {currentFieldData.avg_years} Years
                    </span>
                  </div>
                  <div>
                    <span className="text-[10px] font-mono text-zinc-500 block">Median Disposal</span>
                    <span className="font-serif font-bold text-white text-lg">
                      {currentFieldData.median_years} Years
                    </span>
                  </div>
                </div>
              </div>

              {/* Lifecycle Stage Split Visual */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div className="p-3.5 rounded-xl bg-white/[0.02] space-y-1.5">
                  <span className="text-[11px] font-semibold text-zinc-300 flex items-center gap-1.5">
                    <Hourglass className="w-3.5 h-3.5 text-amber-500" />
                    Lower Court / High Court Stage
                  </span>
                  <div className="font-mono text-xl font-bold text-zinc-100">
                    {currentFieldData.lower_stage_years} Years
                  </div>
                </div>

                <div className="p-3.5 rounded-xl bg-white/[0.02] space-y-1.5">
                  <span className="text-[11px] font-semibold text-zinc-300 flex items-center gap-1.5">
                    <Scale className="w-3.5 h-3.5 text-orange-500" />
                    Supreme Court Appellate Stage
                  </span>
                  <div className="font-mono text-xl font-bold text-orange-400">
                    {currentFieldData.sc_stage_years} Years
                  </div>
                </div>
              </div>

              {/* Distribution Range Percentiles */}
              <div className="space-y-2 pt-2">
                <span className="text-xs font-mono text-zinc-400 block">
                  Litigation Duration Distribution ({currentFieldData.field}):
                </span>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                  {(currentFieldData.distribution || []).map((dst, idx) => (
                    <div key={idx} className="p-3 rounded-xl bg-white/[0.02] space-y-1">
                      <div className="flex items-center justify-between text-[11px] font-mono">
                        <span className="text-zinc-400">{dst.range}</span>
                        <span className="text-orange-400 font-bold">{dst.pct}%</span>
                      </div>
                      <div className="w-full bg-white/[0.05] h-1.5 rounded-full overflow-hidden">
                        <div 
                          className="bg-orange-600 h-full rounded-full" 
                          style={{ width: `${dst.pct}%` }} 
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Chart 1: Practice Area Breakdown by Year (2000–2025) */}
      <div className="p-6 rounded-2xl bg-white/[0.025] space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="font-serif text-base font-bold text-white flex items-center gap-2">
              <TrendingUp className="w-4 h-4 text-orange-500" />
              Practice Area Breakdown by Year ({data.timeline_span || '2000–2026'})
            </h2>
          </div>

          <div className="flex items-center bg-white/[0.03] p-1 rounded-xl text-xs shrink-0">
            {[
              { id: 'stacked', label: 'Stacked Bar' },
              { id: 'percent', label: 'Share %' },
              { id: 'lines', label: 'Trend Lines' },
            ].map(tab => (
              <button
                key={tab.id}
                onClick={() => setChartView(tab.id)}
                className={`px-3 py-1.5 rounded-lg font-medium transition-all ${
                  chartView === tab.id ? 'bg-orange-600 text-white shadow-sm' : 'text-zinc-400 hover:text-white'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        <div className="h-72 w-full pt-2">
          <ResponsiveContainer width="100%" height="100%">
            {chartView === 'lines' ? (
              <LineChart data={yearlyCatData} margin={{ top: 10, right: 12, left: -10, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" vertical={false} />
                <XAxis 
                  dataKey="year" 
                  stroke="#27272a" 
                  tick={{ fill: '#71717a', fontSize: 11 }} 
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis 
                  stroke="#27272a" 
                  tick={{ fill: '#71717a', fontSize: 11 }}
                  tickFormatter={(v) => `${v}`}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const d = payload[0].payload;
                      const items = [...activeCategories]
                        .map(c => ({ ...c, cnt: d[c.name] || 0 }))
                        .sort((a, b) => b.cnt - a.cnt);
                      return (
                        <div className="bg-[#141318] px-3.5 py-2.5 rounded-xl shadow-xl border border-white/[0.06] space-y-1.5 min-w-[225px]">
                          <div className="flex items-center justify-between border-b border-white/[0.06] pb-1">
                            <span className="font-semibold text-white text-xs">Year {d.year}</span>
                            <span className="text-[10px] font-mono text-zinc-400">{d.total} total</span>
                          </div>
                          {items.map(c => {
                            const pct = d.total > 0 ? ((c.cnt / d.total) * 100).toFixed(1) : '0.0';
                            return (
                              <div key={c.name} className="flex items-center justify-between gap-3 text-[11px]">
                                <span className="flex items-center gap-1.5 text-zinc-300">
                                  <span className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: c.color }} />
                                  {c.short}
                                </span>
                                <span className="font-mono font-semibold text-zinc-100">
                                  {c.cnt} <span className="text-zinc-500 font-normal">({pct}%)</span>
                                </span>
                              </div>
                            );
                          })}
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                {activeCategories.map(c => (
                  <Line
                    key={c.name}
                    type="monotone"
                    dataKey={c.name}
                    stroke={c.color}
                    strokeWidth={2}
                    dot={false}
                    activeDot={{ r: 4, strokeWidth: 0 }}
                  />
                ))}
              </LineChart>
            ) : (
              <BarChart data={yearlyCatData} margin={{ top: 10, right: 12, left: -10, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" vertical={false} />
                <XAxis 
                  dataKey="year" 
                  stroke="#27272a" 
                  tick={{ fill: '#71717a', fontSize: 11 }} 
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis 
                  stroke="#27272a" 
                  tick={{ fill: '#71717a', fontSize: 11 }}
                  domain={chartView === 'percent' && !focusedCategory ? [0, 100] : [0, 'auto']}
                  tickFormatter={(v) => chartView === 'percent' ? `${v}%` : `${v}`}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  cursor={{ fill: 'rgba(255,255,255,0.04)' }}
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const d = payload[0].payload;
                      const items = [...activeCategories]
                        .map(c => {
                          const raw = chartView === 'percent' ? (d[`__raw_${c.name}`] || 0) : (d[c.name] || 0);
                          return { ...c, cnt: raw };
                        })
                        .sort((a, b) => b.cnt - a.cnt);
                      return (
                        <div className="bg-[#141318] px-3.5 py-2.5 rounded-xl shadow-xl border border-white/[0.06] space-y-1.5 min-w-[225px]">
                          <div className="flex items-center justify-between border-b border-white/[0.06] pb-1">
                            <span className="font-semibold text-white text-xs">Year {d.year}</span>
                            <span className="text-[10px] font-mono text-zinc-400">{d.total} total cases</span>
                          </div>
                          {items.map(c => {
                            const pct = d.total > 0 ? ((c.cnt / d.total) * 100).toFixed(1) : '0.0';
                            return (
                              <div key={c.name} className="flex items-center justify-between gap-3 text-[11px]">
                                <span className="flex items-center gap-1.5 text-zinc-300">
                                  <span className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: c.color }} />
                                  {c.short}
                                </span>
                                <span className="font-mono font-semibold text-zinc-100">
                                  {c.cnt} <span className="text-zinc-500 font-normal">({pct}%)</span>
                                </span>
                              </div>
                            );
                          })}
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                {[...activeCategories].reverse().map((c, idx, arr) => (
                  <Bar
                    key={c.name}
                    dataKey={c.name}
                    stackId="a"
                    fill={c.color}
                    radius={idx === arr.length - 1 ? [3, 3, 0, 0] : [0, 0, 0, 0]}
                  />
                ))}
              </BarChart>
            )}
          </ResponsiveContainer>
        </div>

        {/* Interactive Practice Area Filter Legend */}
        <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-white/[0.04]">
          <button
            onClick={() => setFocusedCategory(null)}
            className={`px-2.5 py-1 rounded-lg text-[11px] font-medium transition-all ${
              focusedCategory === null
                ? 'bg-orange-600/20 text-orange-300 border border-orange-500/30'
                : 'bg-white/[0.03] text-zinc-400 hover:text-zinc-200 border border-transparent'
            }`}
          >
            All Domains
          </button>
          {CATEGORY_META.map(c => {
            const isSelected = focusedCategory === c.name;
            const isDimmed = focusedCategory !== null && !isSelected;
            return (
              <button
                key={c.name}
                onClick={() => setFocusedCategory(isSelected ? null : c.name)}
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] transition-all border ${
                  isSelected
                    ? 'bg-white/[0.08] text-white border-white/20 font-semibold'
                    : isDimmed
                    ? 'bg-white/[0.015] text-zinc-500 border-transparent opacity-60 hover:opacity-100'
                    : 'bg-white/[0.03] text-zinc-300 border-transparent hover:bg-white/[0.06]'
                }`}
              >
                <span className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: c.color }} />
                <span>{c.short}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Chart 2 & Practice Breakdown (Merged Canvas) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 p-6 rounded-2xl bg-white/[0.025] space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="font-serif text-base font-bold text-white flex items-center gap-2">
                <PieIcon className="w-4 h-4 text-orange-500" />
                Practice Area Distribution
              </h2>
            </div>
            <div className="flex items-center bg-white/[0.03] p-1 rounded-xl text-xs">
              <button
                onClick={() => setCatView('pie')}
                className={`px-3 py-1.5 rounded-lg font-medium transition-all ${
                  catView === 'pie' ? 'bg-orange-600 text-white shadow-sm' : 'text-zinc-400 hover:text-white'
                }`}
              >
                Donut
              </button>
              <button
                onClick={() => setCatView('bar')}
                className={`px-3 py-1.5 rounded-lg font-medium transition-all ${
                  catView === 'bar' ? 'bg-orange-600 text-white shadow-sm' : 'text-zinc-400 hover:text-white'
                }`}
              >
                Bar
              </button>
            </div>
          </div>

          <div className={`${catView === 'bar' ? 'h-[390px]' : 'h-72'} w-full pt-1 transition-all`}>
            <ResponsiveContainer width="100%" height="100%">
              {catView === 'pie' ? (
                <PieChart>
                  <Pie
                    data={cats}
                    cx="50%"
                    cy="50%"
                    innerRadius={55}
                    outerRadius={85}
                    paddingAngle={3}
                    dataKey="value"
                  >
                    {cats.map((entry, index) => (
                      <Cell key={`c-${index}`} fill={CATEGORY_COLOR_MAP[entry.name] || ORANGE_PALETTE[index % ORANGE_PALETTE.length]} />
                    ))}
                  </Pie>
                  <Tooltip
                    content={({ active, payload }) => {
                      if (active && payload && payload.length) {
                        const d = payload[0].payload;
                        const pct = catTotal > 0 ? ((d.value / catTotal) * 100).toFixed(1) : 0;
                        return (
                          <div className="bg-[#141318] px-3 py-2 rounded-xl shadow-xl">
                            <p className="font-semibold text-white text-xs">{d.name}</p>
                            <p className="text-orange-400 text-xs font-mono font-bold mt-0.5">
                              {d.value.toLocaleString()} cases ({pct}%)
                            </p>
                          </div>
                        );
                      }
                      return null;
                    }}
                  />
                  <Legend 
                    formatter={(val) => <span className="text-xs text-zinc-300">{val}</span>} 
                    iconType="circle" 
                    iconSize={8}
                  />
                </PieChart>
              ) : (
                <BarChart data={cats} layout="vertical" margin={{ top: 10, right: 30, left: 15, bottom: 10 }}>
                  <XAxis type="number" stroke="#27272a" tick={{ fill: '#71717a', fontSize: 10 }} axisLine={false} tickLine={false} />
                  <YAxis type="category" dataKey="name" width={185} interval={0} stroke="#27272a" tick={renderCustomYAxisTick} axisLine={false} tickLine={false} />
                  <Tooltip
                    content={({ active, payload }) => {
                      if (active && payload && payload.length) {
                        const d = payload[0].payload;
                        return (
                          <div className="bg-[#141318] px-3 py-2 rounded-xl shadow-xl">
                            <p className="font-semibold text-white text-xs">{d.name}</p>
                            <p className="text-orange-400 text-xs font-mono font-bold mt-0.5">
                              {d.value.toLocaleString()} cases
                            </p>
                          </div>
                        );
                      }
                      return null;
                    }}
                  />
                  <Bar dataKey="value" barSize={18} radius={[0, 6, 6, 0]}>
                    {cats.map((entry, index) => (
                      <Cell key={`cb-${index}`} fill={CATEGORY_COLOR_MAP[entry.name] || ORANGE_PALETTE[index % ORANGE_PALETTE.length]} />
                    ))}
                  </Bar>
                </BarChart>
              )}
            </ResponsiveContainer>
          </div>
        </div>

        {/* Breakdown bars */}
        <div className="lg:col-span-5 p-6 rounded-2xl bg-white/[0.025] flex flex-col">
          <h3 className="font-serif text-sm font-bold text-white mb-5 shrink-0">
            Subject Jurisprudence Allocation
          </h3>

          <div className="flex-1 flex flex-col justify-between gap-3.5">
            {cats.map((c, i) => {
              const pct = catTotal > 0 ? ((c.value / catTotal) * 100).toFixed(1) : 0;
              const color = CATEGORY_COLOR_MAP[c.name] || ORANGE_PALETTE[i % ORANGE_PALETTE.length];
              return (
                <div key={c.name} className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <div className="flex items-center gap-2">
                      <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: color }} />
                      <span className="text-zinc-200">{c.name}</span>
                    </div>
                    <span className="font-mono text-orange-400 text-[11px] font-semibold">
                      {pct}% ({c.value.toLocaleString()})
                    </span>
                  </div>
                  <div className="w-full h-1.5 bg-white/[0.03] rounded-full overflow-hidden">
                    <div className="h-full rounded-full" style={{ width: `${pct}%`, backgroundColor: color }} />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
