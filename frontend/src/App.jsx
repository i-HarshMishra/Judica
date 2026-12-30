import React, { useState, useEffect, useRef } from 'react';
import { MessageSquare, BarChart3, Scale } from 'lucide-react';
import Sidebar from './components/Sidebar';
import ChatView from './components/ChatView';
import SourceDrawer from './components/SourceDrawer';
import AnalyticsDashboard from './components/AnalyticsDashboard';
import {
  fetchThreads, createThread, fetchThreadMessages,
  renameThread, deleteThread, streamChat
} from './services/api';

export default function App() {
  const [activeTab, setActiveTab] = useState('chat');
  const [threads, setThreads] = useState([]);
  const [activeThreadId, setActiveThreadId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [isLoadingThread, setIsLoadingThread] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [isSearching, setIsSearching] = useState(false);
  const [streamingMessage, setStreamingMessage] = useState(null);
  const [activeSteps, setActiveSteps] = useState([]);
  const [yearFrom, setYearFrom] = useState('2000');
  const [yearTo, setYearTo] = useState('2026');
  const [drawerSources, setDrawerSources] = useState([]);
  const [drawerOpen, setDrawerOpen] = useState(false);

  const threadCacheRef = useRef(new Map());
  const selectAbortRef = useRef(null);
  const activeThreadIdRef = useRef(null);

  useEffect(() => {
    activeThreadIdRef.current = activeThreadId;
  }, [activeThreadId]);

  useEffect(() => { loadThreads(true); }, []);

  const prefetchThread = async (id) => {
    if (!id || threadCacheRef.current.has(id)) return;
    try {
      const res = await fetchThreadMessages(id);
      threadCacheRef.current.set(id, res.messages || []);
    } catch {
      // Ignore silent prefetch errors
    }
  };

  const loadThreads = async (autoSelect = false) => {
    try {
      const data = await fetchThreads();
      setThreads(data);
      if (autoSelect && data.length > 0) {
        handleSelectThread(data[0].id);
        // Warm top 3 recent threads quietly in the background
        data.slice(1, 4).forEach((t) => prefetchThread(t.id));
      } else if (autoSelect) {
        setActiveThreadId(null);
        setMessages([]);
      }
    } catch (err) { console.error(err); }
  };

  const handleSelectThread = async (id) => {
    if (!id) return;
    selectAbortRef.current?.abort();
    const controller = new AbortController();
    selectAbortRef.current = controller;

    setActiveThreadId(id);
    activeThreadIdRef.current = id;
    setActiveSteps([]);
    setStreamingMessage(null);
    setDrawerOpen(false);
    if (activeTab !== 'chat') setActiveTab('chat');

    const cached = threadCacheRef.current.get(id);
    if (cached) {
      setMessages(cached);
      setIsLoadingThread(false);
    } else {
      setMessages([]);
      setIsLoadingThread(true);
    }

    try {
      const res = await fetchThreadMessages(id, controller.signal);
      const freshMessages = res.messages || [];
      threadCacheRef.current.set(id, freshMessages);
      if (activeThreadIdRef.current === id) {
        setMessages(freshMessages);
      }
    } catch (err) {
      if (err.name !== 'AbortError') console.error(err);
    } finally {
      if (activeThreadIdRef.current === id) {
        setIsLoadingThread(false);
      }
    }
  };

  const handleNewThread = () => {
    selectAbortRef.current?.abort();
    setActiveThreadId(null);
    activeThreadIdRef.current = null;
    setMessages([]);
    setIsLoadingThread(false);
    setActiveSteps([]);
    setStreamingMessage(null);
    setDrawerOpen(false);
    if (activeTab !== 'chat') setActiveTab('chat');
  };

  const handleRenameThread = async (id, title) => {
    try {
      await renameThread(id, title);
      setThreads(prev => prev.map(t => t.id === id ? { ...t, title } : t));
    } catch (err) { console.error(err); }
  };

  const handleDeleteThread = async (id) => {
    try {
      await deleteThread(id);
      threadCacheRef.current.delete(id);
      const rest = threads.filter(t => t.id !== id);
      setThreads(rest);
      if (activeThreadId === id) {
        rest.length > 0 ? handleSelectThread(rest[0].id) : handleNewThread();
      }
    } catch (err) { console.error(err); }
  };

  const handleSendMessage = async (queryText) => {
    if (!queryText.trim() || isSearching) return;
    let tid = activeThreadId;
    if (!tid) {
      try {
        const initialTitle = queryText.slice(0, 32).trim() + (queryText.length > 32 ? '...' : '');
        const t = await createThread(initialTitle);
        setThreads(prev => [t, ...prev]);
        tid = t.id;
        setActiveThreadId(t.id);
      } catch { return; }
    } else {
      // If thread still has default name, give immediate optimistic preview
      setThreads(prev => prev.map(t => 
        t.id === tid && (t.title === 'New Legal Inquiry' || t.title === 'New Inquiry')
          ? { ...t, title: queryText.slice(0, 32).trim() + (queryText.length > 32 ? '...' : '') }
          : t
      ));
    }
    setMessages(prev => [...prev, { id: `u_${Date.now()}`, role: 'user', content: queryText, sources: [], steps: [], created_at: new Date().toISOString() }]);
    setIsSearching(true);
    setActiveSteps([]);
    setStreamingMessage({ id: `a_${Date.now()}`, role: 'assistant', content: '', sources: [], steps: [], created_at: new Date().toISOString() });

    let sources = [], steps = [];
    await streamChat({
      threadId: tid, query: queryText, yearFrom, yearTo,
      onEvent: (e) => { 
        if (e.type === 'thread_title') {
          setThreads(prev => prev.map(t => t.id === e.thread_id ? { ...t, title: e.title } : t));
        } else if (e.type === 'step_start') {
          setActiveSteps(prev => {
            const exists = prev.find(s => s.step === e.step);
            if (exists) return prev.map(s => s.step === e.step ? { ...s, ...e, status: 'running' } : s);
            return [...prev, { ...e, status: 'running' }];
          });
        } else if (e.type === 'step_done') {
          setActiveSteps(prev => {
            const exists = prev.find(s => s.step === e.step);
            if (exists) return prev.map(s => s.step === e.step ? { ...s, data: e.data, status: 'done' } : s);
            return [...prev, { step: e.step, name: e.name || `Stage ${e.step}`, data: e.data, status: 'done' }];
          });
          const existingIdx = steps.findIndex(s => s.step === e.step);
          if (existingIdx >= 0) {
            steps[existingIdx] = { step: e.step, name: e.name || `Stage ${e.step}`, data: e.data, status: 'done' };
          } else {
            steps.push({ step: e.step, name: e.name || `Stage ${e.step}`, data: e.data, status: 'done' });
          }
        } else if (e.type === 'sources') {
          sources = e.sources || [];
          setStreamingMessage(p => p ? { ...p, sources } : null);
        }
      },
      onToken: (tok) => { setStreamingMessage(p => p ? { ...p, content: p.content + tok } : null); },
      onError: (err) => { setIsSearching(false); setStreamingMessage(p => p ? { ...p, content: p.content + `\n\n⚠️ ${err.message}` } : null); },
      onDone: (d) => {
        setIsSearching(false);
        if (d?.title) {
          setThreads(prev => prev.map(t => t.id === tid ? { ...t, title: d.title } : t));
        }
        setStreamingMessage(p => { 
          if (p) {
            const finalSteps = (d.steps && d.steps.length > 0) ? d.steps : steps;
            const finalSources = (d.sources && d.sources.length > 0) ? d.sources : sources;
            setMessages(m => {
              const updated = [...m, { 
                ...p, 
                content: d.content || p.content, 
                sources: finalSources, 
                steps: finalSteps 
              }];
              threadCacheRef.current.set(tid, updated);
              return updated;
            }); 
          } 
          return null; 
        });
        setActiveSteps([]);
        loadThreads(false);
      },
    });
  };

  return (
    <div className="flex flex-col h-screen w-screen overflow-hidden bg-[#0a090d] text-zinc-100 select-text">
      {/* Top Seamless Borderless Header */}
      <header className="h-16 px-6 flex items-center justify-between shrink-0 z-30 bg-[#0d0c12] border-b border-white/[0.08] relative">
        {/* Brand Logo - Left */}
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-orange-600 flex items-center justify-center text-white shadow-sm">
            <Scale className="w-5 h-5" />
          </div>
          <div className="flex items-baseline gap-2">
            <span className="font-serif font-black tracking-widest text-lg text-white">JUDICA</span>
          </div>
        </div>

        {/* Center-Aligned Fluid Nav Pills (aligned with active workspace center) */}
        <nav
          className={`absolute -translate-x-1/2 flex items-center gap-1.5 bg-[#14131c] border border-white/[0.10] p-1 rounded-xl transition-all ${
            activeTab === 'chat'
              ? sidebarCollapsed
                ? 'left-[calc(50%+2rem)]'
                : 'left-1/2 md:left-[calc(50%+9rem)]'
              : 'left-1/2'
          }`}
        >
          <button
            onClick={() => setActiveTab('chat')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold transition-all ${
              activeTab === 'chat'
                ? 'bg-orange-600 text-white shadow-sm'
                : 'text-zinc-400 hover:text-white hover:bg-white/[0.04]'
            }`}
          >
            <MessageSquare className="w-3.5 h-3.5" />
            <span>Research Assistant</span>
          </button>

          <button
            onClick={() => setActiveTab('analytics')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold transition-all ${
              activeTab === 'analytics'
                ? 'bg-orange-600 text-white shadow-sm'
                : 'text-zinc-400 hover:text-white hover:bg-white/[0.04]'
            }`}
          >
            <BarChart3 className="w-3.5 h-3.5" />
            <span>Judicial Analytics</span>
          </button>
        </nav>
      </header>

      {/* Main View Area - seamless integration */}
      <div className="flex-1 flex overflow-hidden">
        {activeTab === 'chat' && (
          <>
            <Sidebar
              threads={threads}
              activeThreadId={activeThreadId}
              onSelectThread={handleSelectThread}
              onPrefetchThread={prefetchThread}
              onNewThread={handleNewThread}
              onRenameThread={handleRenameThread}
              onDeleteThread={handleDeleteThread}
              collapsed={sidebarCollapsed}
              onToggleCollapse={() => setSidebarCollapsed(!sidebarCollapsed)}
            />
            <ChatView
              messages={messages}
              streamingMessage={streamingMessage}
              activeSteps={activeSteps}
              isSearching={isSearching}
              isLoadingThread={isLoadingThread}
              onSendMessage={handleSendMessage}
              onOpenSources={(s) => { setDrawerSources(s); setDrawerOpen(true); }}
              yearFrom={yearFrom}
              yearTo={yearTo}
              onYearChange={(f, t) => { setYearFrom(f); setYearTo(t); }}
            />
            <SourceDrawer
              sources={drawerSources}
              open={drawerOpen}
              onClose={() => setDrawerOpen(false)}
            />
          </>
        )}
        {activeTab === 'analytics' && <AnalyticsDashboard />}
      </div>
    </div>
  );
}
