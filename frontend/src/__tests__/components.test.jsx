import React from 'react';
import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';
import FileUpload from '../components/FileUpload';
import TabularGrid from '../components/TabularGrid';
import ProgressTracker from '../components/ProgressTracker';

describe('FileUpload, TabularGrid, and ProgressTracker UI flows', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it('validates file extension and uploads supported CSV datasets', async () => {
    const mockApi = {
      uploadDataset: vi.fn().mockResolvedValue({
        dataset_id: 'ds-101abcdef',
        filename: 'sales.csv',
        type: 'tabular',
        size: 2048,
        sha256: 'deadbeef1234567890abcdef',
      }),
    };
    const onUploadSuccess = vi.fn();
    const { container } = render(<FileUpload api={mockApi} onUploadSuccess={onUploadSuccess} />);
    const input = container.querySelector('input[type="file"]');

    const badFile = new File(['MZ'], 'malware.exe', { type: 'application/octet-stream' });
    fireEvent.change(input, { target: { files: [badFile] } });
    expect(await screen.findByText(/Unsupported file format '\.exe'/i)).toBeInTheDocument();
    expect(mockApi.uploadDataset).not.toHaveBeenCalled();

    const csvFile = new File(['id,val\n1,42\n'], 'sales.csv', { type: 'text/csv' });
    fireEvent.change(input, { target: { files: [csvFile] } });

    await waitFor(() => {
      expect(mockApi.uploadDataset).toHaveBeenCalledWith(csvFile);
      expect(onUploadSuccess).toHaveBeenCalledWith(
        expect.objectContaining({ dataset_id: 'ds-101abcdef', filename: 'sales.csv' }),
      );
    });
    expect(await screen.findByText('sales.csv')).toBeInTheDocument();
    expect(screen.getByText(/ID: ds-101ab/i)).toBeInTheDocument();
  });

  it('renders empty and populated dataset preview states in TabularGrid', () => {
    const { rerender } = render(<TabularGrid previewData={null} onPageChange={vi.fn()} loading={false} />);
    expect(screen.getByText(/No tabular preview data loaded/i)).toBeInTheDocument();

    rerender(
      <TabularGrid
        previewData={{
          columns: ['customer', 'revenue'],
          rows: [
            { customer: 'Acme', revenue: 1200 },
            { customer: 'Beta', revenue: 350 },
          ],
          total_rows: 2,
          page: 1,
          limit: 50,
          total_pages: 1,
          profile: {
            total_rows: 2,
            total_cols: 2,
            memory_mb: 0.01,
            duplicate_rows: 0,
            numeric_columns: ['revenue'],
            columns: {
              customer: { dtype: 'object' },
              revenue: { dtype: 'int64' },
            },
          },
        }}
        onPageChange={vi.fn()}
        loading={false}
      />,
    );

    expect(screen.getByText('Acme')).toBeInTheDocument();
    expect(screen.getByText('1200')).toBeInTheDocument();

    const search = screen.getByPlaceholderText(/Filter current view rows/i);
    fireEvent.change(search, { target: { value: 'Beta' } });
    expect(screen.queryByText('Acme')).not.toBeInTheDocument();
    expect(screen.getByText('Beta')).toBeInTheDocument();
  });

  it('polls job status until COMPLETED and triggers completion callback', async () => {
    vi.useFakeTimers();
    const getJobStatus = vi
      .fn()
      .mockResolvedValueOnce({
        job_id: 'job-9',
        status: 'PROCESSING',
        progress_percent: 45,
        current_stage: 'Imputing Missing Values',
        execution_mode: 'batch',
        elapsed_ms: null,
      })
      .mockResolvedValueOnce({
        job_id: 'job-9',
        status: 'COMPLETED',
        progress_percent: 100,
        current_stage: 'Complete',
        execution_mode: 'batch',
        elapsed_ms: 420,
      });
    const getJobBenchmarks = vi.fn().mockResolvedValue([
      { stage_name: 'Tabular Imputation', latency_ms: 12.5, memory_delta_mb: 0.5, cpu_percent: 20 },
    ]);
    const onJobCompleted = vi.fn();

    render(
      <ProgressTracker
        api={{ getJobStatus, getJobBenchmarks }}
        jobId="job-9"
        onJobCompleted={onJobCompleted}
      />,
    );

    await act(async () => {
      await Promise.resolve();
    });
    expect(screen.getByText(/Pipeline Executing/i)).toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(750);
    });

    expect(getJobStatus).toHaveBeenCalledTimes(2);
    expect(screen.getByText(/Pipeline Completed Successfully/i)).toBeInTheDocument();
    expect(onJobCompleted).toHaveBeenCalledWith(expect.objectContaining({ job_id: 'job-9', status: 'COMPLETED' }));
  });
});
