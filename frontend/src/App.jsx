import React, { useEffect, useRef, useState } from 'react';

// Runs on the audio thread: mic audio -> 16 kHz mono PCM16 in ~100 ms chunks
const WORKLET = `
class P extends AudioWorkletProcessor {
  constructor() {
    super();
    this.r = sampleRate / 16000; this.pos = 0; this.acc = 0; this.cnt = 0;
    this.out = new Int16Array(1600); this.oi = 0;
    this.port.onmessage = (e) => { if (e.data === 'flush') this.emit(); };
  }
  emit() {
    if (!this.oi) return;
    const c = this.out.slice(0, this.oi);
    this.port.postMessage(c.buffer, [c.buffer]);
    this.oi = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.acc += ch[i]; this.cnt++; this.pos++;
      if (this.pos >= this.r) {
        this.pos -= this.r;
        const v = Math.max(-1, Math.min(1, this.acc / this.cnt));
        this.acc = 0; this.cnt = 0;
        this.out[this.oi++] = v < 0 ? v * 32768 : v * 32767;
        if (this.oi === this.out.length) this.emit();
      }
    }
    return true;
  }
}
registerProcessor('p', P);
`;

const BASE = import.meta.env.VITE_API_URL || '';
const wsUrl = () => (BASE || window.location.origin).replace(/^http/, 'ws') + '/ws/transcribe';
const api = (path, options) =>
  fetch(`${BASE}/api${path}`, { headers: { 'Content-Type': 'application/json' }, ...options }).then((r) => r.json());

// Colour each word by script: Devanagari = Hindi (red), Latin = English (blue)
function Coloured({ text }) {
  let lang = 'en';
  return (
    <span>
      {text.split(/(\s+)/).map((w, i) => {
        if (/[ऀ-ॿ]/.test(w)) lang = 'hi';
        else if (/[A-Za-z]/.test(w)) lang = 'en';
        return <span key={i} className={lang}>{w}</span>;
      })}
    </span>
  );
}

export default function App() {
  const [status, setStatus] = useState('idle'); // idle | listening | stopping
  const [finalText, setFinalText] = useState('');
  const [interim, setInterim] = useState('');
  const [error, setError] = useState('');
  const [items, setItems] = useState([]);
  const [editId, setEditId] = useState(null);
  const [editText, setEditText] = useState('');
  const rec = useRef({});

  const load = () => api('/transcriptions').then((d) => Array.isArray(d) && setItems(d)).catch(() => {});
  useEffect(() => { load(); }, []);

  function cleanup() {
    const r = rec.current;
    r.stream?.getTracks().forEach((t) => t.stop());
    try { r.ctx?.close(); } catch { /* ignore */ }
    try { r.ws?.close(); } catch { /* ignore */ }
    rec.current = {};
  }

  async function start() {
    setError('');
    setFinalText('');
    setInterim('');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
      });
      const ctx = new AudioContext();
      const url = URL.createObjectURL(new Blob([WORKLET], { type: 'application/javascript' }));
      await ctx.audioWorklet.addModule(url);
      const node = new AudioWorkletNode(ctx, 'p');
      const mute = ctx.createGain();
      mute.gain.value = 0;
      ctx.createMediaStreamSource(stream).connect(node);
      node.connect(mute).connect(ctx.destination);

      const ws = new WebSocket(wsUrl());
      ws.binaryType = 'arraybuffer';
      await new Promise((ok, fail) => { ws.onopen = ok; ws.onerror = () => fail(new Error('Cannot reach the server')); });

      rec.current = { stream, ctx, node, ws, text: '' };
      node.port.onmessage = (e) => ws.readyState === 1 && ws.send(e.data);
      ws.onmessage = (e) => {
        const m = JSON.parse(e.data);
        if (m.error) { setError(m.error); cleanup(); setStatus('idle'); return; }
        if (m.type === 'interim') setInterim(m.text);
        if (m.type === 'final') {
          rec.current.text += (rec.current.text ? ' ' : '') + m.text;
          setFinalText(rec.current.text);
          setInterim('');
        }
        if (m.type === 'done') rec.current.finish?.();
      };
      setStatus('listening');
    } catch (e) {
      cleanup();
      setStatus('idle');
      setError(e.name === 'NotAllowedError' ? 'Microphone is blocked. Allow it in the address bar.' : e.message);
    }
  }

  function stop() {
    const r = rec.current;
    setStatus('stopping');
    let done = false;
    const finish = async () => {
      if (done) return;
      done = true;
      const text = r.text;
      cleanup();
      setInterim('');
      setStatus('idle');
      if (text) {
        await api('/transcriptions', { method: 'POST', body: JSON.stringify({ text }) });
        load();
      }
    };
    r.finish = finish;
    r.node.port.postMessage('flush');
    r.stream.getTracks().forEach((t) => t.stop());
    setTimeout(() => r.ws.readyState === 1 && r.ws.send('stop'), 200);
    setTimeout(finish, 20000); // safety net
  }

  const saveEdit = async () => {
    await api(`/transcriptions/${editId}`, { method: 'PUT', body: JSON.stringify({ text: editText }) });
    setEditId(null);
    load();
  };
  const remove = async (id) => {
    if (window.confirm('Delete this transcription?')) {
      await api(`/transcriptions/${id}`, { method: 'DELETE' });
      load();
    }
  };

  const showing = finalText || interim;

  return (
    <main className="wrap">
      <h1>Speech to Text <small>हिंदी + English · Whisper</small></h1>
      <p className="sub">
        Speak Hindi, English or both. Hindi words show in <b className="hi">Devanagari</b>, English in <b className="en">English</b>.
      </p>

      <button
        className={`mic ${status}`}
        onClick={status === 'idle' ? start : status === 'listening' ? stop : undefined}
        disabled={status === 'stopping'}
      >
        {status === 'idle' && '🎤 Start speaking'}
        {status === 'listening' && '⏹ Stop & save'}
        {status === 'stopping' && 'Finishing…'}
      </button>

      {error && <div className="error">{error}</div>}

      <div className="box">
        {showing ? (
          <>
            <Coloured text={finalText} />
            {interim && <span className="interim"> {finalText ? '' : ''}<Coloured text={interim} /></span>}
          </>
        ) : (
          <span className="hint">{status === 'listening' ? 'Listening… speak now.' : 'Your words will appear here.'}</span>
        )}
      </div>
      <p className="hint small">Grey text is a live preview. It is replaced by the final text when you pause.</p>

      <h2>History ({items.length})</h2>
      {items.length === 0 && <p className="hint">Nothing saved yet.</p>}
      {items.map((it) => (
        <div className="item" key={it.id}>
          {editId === it.id ? (
            <>
              <textarea value={editText} onChange={(e) => setEditText(e.target.value)} rows={3} />
              <div className="btns">
                <button onClick={saveEdit}>Save</button>
                <button onClick={() => setEditId(null)}>Cancel</button>
              </div>
            </>
          ) : (
            <>
              <p><Coloured text={it.text} /></p>
              <div className="meta">
                <span>{new Date(it.created_at).toLocaleString()}</span>
                <span className="btns">
                  <button onClick={() => { setEditId(it.id); setEditText(it.text); }}>Edit</button>
                  <button className="del" onClick={() => remove(it.id)}>Delete</button>
                </span>
              </div>
            </>
          )}
        </div>
      ))}
    </main>
  );
}
