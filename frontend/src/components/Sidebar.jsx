import React, { useState } from 'react';
import { MessageSquare, Plus, Trash2, Edit2, Search, ChevronLeft, ChevronRight, Scale } from 'lucide-react';

export default function Sidebar({
  threads,
  activeThreadId,
  onSelectThread,
  onPrefetchThread,
  onNewThread,
  onRenameThread,
  onDeleteThread,
  collapsed,
  onToggleCollapse
}) {
  const [editingId, setEditingId] = useState(null);
  const [editTitle, setEditTitle] = useState('');
  const [searchTerm, setSearchTerm] = useState('');

  const filteredThreads = threads.filter(t =>
    t.title.toLowerCase().includes(searchTerm.toLowerCase())
  );

  const startEditing = (t, e) => {
    e.stopPropagation();
    setEditingId(t.id);
    setEditTitle(t.title);
  };

  const saveEditing = (id, e) => {
    e.stopPropagation();
    if (editTitle.trim()) {
      onRenameThread(id, editTitle.trim());
    }
    setEditingId(null);
  };

  const cancelEditing = (e) => {
    e.stopPropagation();
    setEditingId(null);
  };

  const handleDelete = (id, e) => {
    e.stopPropagation();
    if (confirm('Delete this inquiry thread?')) {
      onDeleteThread(id);
    }
  };

  if (collapsed) {
    return (
      <aside className="w-16 bg-[#13121a] border-r border-white/[0.08] flex flex-col items-center py-4 justify-between select-none shrink-0 transition-all">
        <div className="flex flex-col items-center gap-3">
          <button
            onClick={onToggleCollapse}
            className="p-2.5 text-zinc-400 hover:text-white hover:bg-white/[0.04] rounded-xl transition-all"
            title="Expand Sidebar"
          >
            <ChevronRight className="w-4 h-4" />
          </button>
          <button
            onClick={onNewThread}
            className="p-3 bg-orange-600 hover:bg-orange-500 text-white rounded-xl transition-all shadow-sm"
            title="New Research Inquiry"
          >
            <Plus className="w-4 h-4" />
          </button>
        </div>
        <div className="p-2 text-orange-500">
          <Scale className="w-4 h-4" />
        </div>
      </aside>
    );
  }

  return (
    <aside className="w-72 bg-[#13121a] border-r border-white/[0.08] flex flex-col select-none shrink-0 transition-all">
      {/* Sidebar Top: Action & Toggle */}
      <div className="p-4 flex flex-col gap-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Scale className="w-4 h-4 text-orange-500" />
            <span className="font-serif font-bold text-xs tracking-wider text-zinc-300 uppercase">
              Inquiry Dossiers
            </span>
          </div>
          <button
            onClick={onToggleCollapse}
            className="p-1.5 text-zinc-400 hover:text-white hover:bg-white/[0.04] rounded-lg transition-all"
            title="Collapse Sidebar"
          >
            <ChevronLeft className="w-4 h-4" />
          </button>
        </div>

        <button
          onClick={onNewThread}
          className="w-full flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-orange-600 hover:bg-orange-500 text-white font-medium text-xs transition-all shadow-sm"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>New Research Inquiry</span>
        </button>
      </div>

      {/* Fluid Search Input */}
      <div className="px-4 pb-2">
        <div className="relative">
          <Search className="w-3.5 h-3.5 absolute left-3 top-2.5 text-zinc-500" />
          <input
            type="text"
            placeholder="Search past inquiries..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="w-full pl-9 pr-3 py-2 text-xs bg-white/[0.04] focus:bg-white/[0.07] border border-white/[0.05] focus:border-orange-500/40 rounded-xl text-zinc-200 placeholder-zinc-500 outline-none transition-all"
          />
        </div>
      </div>

      {/* Threads List - seamless floating pills */}
      <div className="flex-1 overflow-y-auto px-3 py-2 space-y-1">
        {filteredThreads.length === 0 ? (
          <div className="p-6 text-center text-xs text-zinc-500">
            {searchTerm ? 'No matching inquiries' : 'No previous conversations'}
          </div>
        ) : (
          filteredThreads.map((t) => {
            const isActive = t.id === activeThreadId;
            const isEditing = t.id === editingId;

            return (
              <div
                key={t.id}
                onClick={() => onSelectThread(t.id)}
                onMouseEnter={() => onPrefetchThread?.(t.id)}
                className={`group flex items-center justify-between px-3.5 py-2.5 rounded-xl cursor-pointer text-xs transition-all ${
                  isActive
                    ? 'bg-orange-950/50 text-white font-medium border border-orange-500/30 shadow-sm'
                    : 'text-zinc-400 hover:bg-white/[0.04] hover:text-white'
                }`}
              >
                <div className="flex items-center gap-2.5 min-w-0 flex-1">
                  <MessageSquare
                    className={`w-3.5 h-3.5 shrink-0 ${
                      isActive ? 'text-orange-400' : 'text-zinc-600 group-hover:text-zinc-400'
                    }`}
                  />
                  {isEditing ? (
                    <input
                      type="text"
                      value={editTitle}
                      onChange={(e) => setEditTitle(e.target.value)}
                      onClick={(e) => e.stopPropagation()}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') saveEditing(t.id, e);
                        if (e.key === 'Escape') cancelEditing(e);
                      }}
                      onBlur={(e) => saveEditing(t.id, e)}
                      autoFocus
                      className="w-full bg-white/[0.06] border border-orange-500/40 px-2 py-0.5 rounded-lg text-xs text-white outline-none focus:border-orange-500"
                    />
                  ) : (
                    <span className="truncate">{t.title}</span>
                  )}
                </div>

                {!isEditing && (
                  <div className="flex items-center gap-1 opacity-0 group-hover:opacity-100 transition-opacity ml-1 shrink-0">
                    <button
                      onClick={(e) => startEditing(t, e)}
                      className="p-1 hover:text-orange-300 text-zinc-400"
                      title="Rename"
                    >
                      <Edit2 className="w-3 h-3" />
                    </button>
                    <button
                      onClick={(e) => handleDelete(t.id, e)}
                      className="p-1 hover:text-orange-400 text-zinc-400"
                      title="Delete"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
}
