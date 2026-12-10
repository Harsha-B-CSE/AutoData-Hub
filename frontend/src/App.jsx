import React, { useEffect, useRef, useState } from 'react';
import { Cpu } from 'lucide-react';
import Dashboard from './components/Dashboard';
import ThreeHeroCanvas from './components/ThreeHeroCanvas';
import { createApi, getHealth } from './services/api';

export default function App() {
  const [health, setHealth] = useState(null);
  const [session, setSession] = useState(null);
  const [connecting, setConnecting] = useState(false);
  const [error, setError] = useState('');
  const tokenInput = useRef(null);

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth(null));
  }, []);

  const connect = async (event) => {
    event.preventDefault();
    const input = tokenInput.current;
    setConnecting(true);
    setError('');
    let api;
    try {
      api = createApi(input.value, (message) => {
        setSession(null);
        setError(message);
      });
      input.value = '';
      const datasets = await api.listDatasets();
      setSession({ api, datasets });
    } catch (err) {
      api?.close();
      input.value = '';
      setError(err.message);
    } finally {
      setConnecting(false);
    }
  };

  const disconnect = () => {
    session.api.close();
    setSession(null);
    setError('');
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      <header className="relative border-b border-slate-800/80 bg-slate-900/80 backdrop-blur sticky top-0 z-30 px-4 sm:px-8 py-3.5 flex items-center justify-between gap-3 overflow-hidden">
        <ThreeHeroCanvas />
        <div className="relative z-10 flex items-center gap-3">
          <div className="w-9 h-9 shrink-0 rounded-xl bg-gradient-to-tr from-brand-600 to-emerald-400 flex items-center justify-center text-white shadow-lg shadow-brand-500/20 font-bold text-lg">A</div>
          <div>
            <h1 className="text-base sm:text-lg font-bold tracking-tight text-white flex items-center gap-2">
              AUTODATA-HUB
              <span className="text-[10px] uppercase font-mono px-2 py-0.5 rounded-full bg-brand-500/10 text-brand-400 border border-brand-500/20">Core v1.0</span>
            </h1>
            <p className="text-[11px] text-slate-400">Dual-Engine Dataset Preprocessing & Performance Optimization Platform</p>
          </div>
        </div>
        <div className="relative z-10 flex items-center gap-4 text-xs">
          {health && (
            <div className="hidden md:flex items-center gap-2 bg-slate-950/80 backdrop-blur px-3 py-1.5 rounded-lg border border-slate-800 text-slate-300">
              <Cpu className="w-3.5 h-3.5 text-brand-500" />
              <span>Workers: <strong className="text-white">{health.worker_cores_allocated}</strong></span>
              <span className="text-slate-600">&bull;</span>
              <span>Max Upload: {health.max_upload_mb} MB</span>
              <span className="text-emerald-400">Ready</span>
            </div>
          )}
          {session && (
            <button type="button" onClick={disconnect} className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 whitespace-nowrap">
              Clear token
            </button>
          )}
        </div>
      </header>

      {session ? <Dashboard api={session.api} initialDatasets={session.datasets} /> : (
        <main className="w-full max-w-md mx-auto p-4 sm:p-6 mt-6">
          <form autoComplete="off" onSubmit={connect} className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-3">
            <label htmlFor="api-token" className="block text-sm font-semibold text-white">API token</label>
            <p id="token-hint" className="text-xs text-slate-400">Enter your token to access your datasets and jobs. It stays in this tab until you clear it or reload.</p>
            <div className="flex gap-2">
              <input id="api-token" ref={tokenInput} type="password" autoComplete="off" autoCapitalize="none" spellCheck={false} required disabled={connecting} aria-describedby="token-hint" className="min-w-0 flex-1 bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-brand-500" />
              <button type="submit" disabled={connecting} className="rounded-lg bg-brand-500 hover:bg-brand-600 disabled:opacity-50 px-3 py-2 text-xs font-medium text-white">
                {connecting ? 'Connecting...' : 'Connect'}
              </button>
            </div>
            {error && <p role="alert" className="text-xs text-red-400">{error}</p>}
          </form>
        </main>
      )}
    </div>
  );
}
