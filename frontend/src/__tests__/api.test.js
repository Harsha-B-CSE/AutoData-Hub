import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { createApi, getHealth } from '../services/api';

describe('API client auth and endpoints', () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  it('calls public health endpoint without Authorization header', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ status: 'healthy', worker_cores_allocated: 3, max_upload_mb: 1024 }),
    });
    globalThis.fetch = fetchMock;

    const health = await getHealth();
    expect(health.status).toBe('healthy');
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/v1/health',
      expect.objectContaining({ credentials: 'omit' }),
    );
    expect(fetchMock.mock.calls[0][1].headers).toBeUndefined();
  });

  it('rejects empty or invalid API tokens before network calls', () => {
    expect(() => createApi('   ')).toThrow('Enter a valid API token.');
    expect(() => createApi('bad\ntoken')).toThrow('Enter a valid API token.');
  });

  it('attaches Bearer Authorization header across authenticated endpoints', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ items: [] }),
    });
    globalThis.fetch = fetchMock;

    const api = createApi('  secret-api-key-123  ');
    await api.listDatasets();
    await api.getJobStatus('job-42');

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(fetchMock.mock.calls[0][0]).toBe('/api/v1/datasets');
    expect(fetchMock.mock.calls[0][1].headers.Authorization).toBe('Bearer secret-api-key-123');
    expect(fetchMock.mock.calls[1][0]).toBe('/api/v1/jobs/job-42');
    expect(fetchMock.mock.calls[1][1].headers.Authorization).toBe('Bearer secret-api-key-123');
  });

  it('revokes session and notifies handler on 401/403 responses', async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: false,
      status: 401,
      json: async () => ({ detail: 'Unauthorized' }),
    });
    const onUnauthorized = vi.fn();
    const api = createApi('expired-token', onUnauthorized);

    await expect(api.listDatasets()).rejects.toThrow('API token rejected');
    expect(onUnauthorized).toHaveBeenCalledTimes(1);
    await expect(api.listJobs()).rejects.toThrow();
  });
});
