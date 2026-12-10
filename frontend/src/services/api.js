const API_BASE = '/api/v1';

export async function getHealth() {
  const res = await fetch(`${API_BASE}/health`, { credentials: 'omit' });
  if (!res.ok) throw new Error('Failed to fetch system health');
  return res.json();
}

export function createApi(token, onUnauthorized) {
  token = token.trim();
  if (!token || /[^\x20-\x7e]/.test(token)) throw new Error('Enter a valid API token.');

  const session = new AbortController();
  function close() {
    token = '';
    session.abort();
  }

  async function request(path, fallback, options = {}) {
    session.signal.throwIfAborted();
    const res = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers: { ...options.headers, Authorization: `Bearer ${token}` },
      signal: options.signal ? AbortSignal.any([session.signal, options.signal]) : session.signal,
      mode: 'same-origin',
      credentials: 'omit',
      redirect: 'error',
      cache: 'no-store',
    });
    session.signal.throwIfAborted();
    if (res.status === 401 || res.status === 403) {
      const message = 'API token rejected. Enter a valid token to reconnect.';
      close();
      onUnauthorized?.(message);
      throw new Error(message);
    }
    if (!res.ok) {
      const { detail } = await res.json().catch(() => ({}));
      throw new Error(typeof detail === 'string' ? detail : `${fallback} (HTTP ${res.status})`);
    }
    return res;
  }

  const json = async (path, fallback, options) => (await request(path, fallback, options)).json();
  const jobPath = (id) => `/jobs/${encodeURIComponent(id)}`;
  const datasetPath = (id) => `/datasets/${encodeURIComponent(id)}`;

  return {
    close,
    listDatasets: () => json('/datasets', 'Failed to list datasets'),
    uploadDataset(file) {
      const body = new FormData();
      body.append('file', file);
      return json('/upload', 'Upload failed', { method: 'POST', body });
    },
    previewDataset(id, page = 1, limit = 50) {
      return json(`${datasetPath(id)}/preview?${new URLSearchParams({ page, limit })}`, 'Failed to load dataset preview');
    },
    getConfigPresets: () => json('/config/presets', 'Failed to fetch config presets'),
    savePreset(name, engineType, parameters) {
      return json('/config/presets', 'Failed to save preset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name, engine_type: engineType, parameters }),
      });
    },
    dispatchJob(datasetId, configId, parameters = null, executionMode = 'batch') {
      return json('/process', 'Failed to dispatch processing job', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dataset_id: datasetId, config_id: configId, parameters, execution_mode: executionMode }),
      });
    },
    listJobs: () => json('/jobs', 'Failed to list jobs'),
    getJobStatus: (id) => json(jobPath(id), 'Failed to get job status'),
    getJobBenchmarks: (id) => json(`${jobPath(id)}/benchmarks`, 'Failed to get benchmarks'),
    getJobQuality: (id) => json(`${jobPath(id)}/quality`, 'Failed to get quality report'),
    getJobDiff: (id, limit = 25) => json(`${jobPath(id)}/diff?${new URLSearchParams({ limit })}`, 'Failed to get job diff'),

    async getImage({ datasetId, jobId, name }, signal) {
      const owner = jobId ? jobPath(jobId) : datasetPath(datasetId);
      const res = await request(`${owner}/image/${encodeURIComponent(name)}`, 'Failed to load image', { signal });
      return res.blob();
    },

    async download(jobId, format, imageName) {
      const route = ['png', 'jpg', 'jpeg'].includes(format) ? 'download-image' : 'export';
      const query = new URLSearchParams({ format });
      if (imageName) query.set('image_name', imageName);
      const res = await request(`${jobPath(jobId)}/${route}?${query}`, 'Download failed');
      const blob = await res.blob();
      session.signal.throwIfAborted();

      const disposition = res.headers.get('Content-Disposition') || '';
      const filename = disposition.match(/filename="([^"]+)"/i)?.[1] || `job-${jobId}.${format}`;
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = filename;
      try {
        document.body.appendChild(link);
        link.click();
      } finally {
        link.remove();
        // Let the browser start reading the blob before releasing it.
        setTimeout(() => URL.revokeObjectURL(link.href), 1000);
      }
    },
  };
}
