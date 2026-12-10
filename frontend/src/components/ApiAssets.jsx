import React, { useEffect, useState } from 'react';

export function ApiImage({ api, datasetId, jobId, name, alt, ...props }) {
  const [src, setSrc] = useState();

  useEffect(() => {
    const controller = new AbortController();
    let url;
    setSrc(undefined);
    api.getImage({ datasetId, jobId, name }, controller.signal).then((blob) => {
      if (controller.signal.aborted) return;
      url = URL.createObjectURL(blob);
      setSrc(url);
    }).catch(() => {
      if (!controller.signal.aborted) setSrc(null);
    });
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [api, datasetId, jobId, name]);

  return <img {...props} src={src ?? undefined} alt={src === null ? `${alt} (preview unavailable)` : alt} />;
}

export function DownloadButton({ api, jobId, format, imageName, onDownloaded, children, ...props }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const download = async () => {
    setBusy(true);
    setError('');
    try {
      await api.download(jobId, format, imageName);
      onDownloaded?.();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <button {...props} type="button" disabled={busy} aria-busy={busy} onClick={download}>
      {children}
      {error && <span role="alert" className="text-xs text-red-400">{error}</span>}
    </button>
  );
}
