const API_BASE = '/api';

export async function fetchThreads() {
  const res = await fetch(`${API_BASE}/threads`);
  if (!res.ok) throw new Error('Failed to load conversation history');
  return res.json();
}

export async function createThread(title = 'New Legal Inquiry') {
  const res = await fetch(`${API_BASE}/threads`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title }),
  });
  if (!res.ok) throw new Error('Failed to create thread');
  return res.json();
}

export async function fetchThreadMessages(threadId, signal) {
  const res = await fetch(`${API_BASE}/threads/${threadId}`, { signal });
  if (!res.ok) throw new Error('Failed to load thread messages');
  return res.json();
}

export async function renameThread(threadId, title) {
  const res = await fetch(`${API_BASE}/threads/${threadId}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title }),
  });
  if (!res.ok) throw new Error('Failed to rename thread');
  return res.json();
}

export async function deleteThread(threadId) {
  const res = await fetch(`${API_BASE}/threads/${threadId}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error('Failed to delete thread');
  return res.json();
}

export async function fetchAnalytics() {
  const res = await fetch(`${API_BASE}/analytics`);
  if (!res.ok) throw new Error('Failed to load judicial analytics');
  return res.json();
}

export async function streamChat({ threadId, query, yearFrom = '2000', yearTo = '2026', onEvent, onToken, onError, onDone }) {
  try {
    const res = await fetch(`${API_BASE}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        thread_id: threadId,
        query,
        year_from: yearFrom,
        year_to: yearTo,
      }),
    });

    if (!res.ok) {
      throw new Error(`Server returned status ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (line.startsWith('data: ')) {
          try {
            const data = JSON.parse(line.slice(6));
            if (data.type === 'token') {
              onToken(data.token);
            } else if (data.type === 'done') {
              onDone(data);
            } else {
              onEvent(data);
            }
          } catch (e) {
            console.error('SSE JSON parse error', e);
          }
        }
      }
    }
  } catch (err) {
    if (onError) onError(err);
  }
}

