import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css';
import loadingGif from '../loading.gif';

function Icon({ type, size = 20 }) {
  const paths = {
    upload: <><path d="M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5" /></>,
    archive: <><rect x="3" y="4" width="18" height="5" rx="2" /><path d="M5 9v12h14V9m-9 4h4" /></>,
    file: <><path d="M14 2H5v20h14V7l-5-5Zm0 0v6h5M8 13h7m-7 4h5" /></>,
    close: <path d="m6 6 12 12M6 18 18 6" />,
    arrow: <path d="M4 12h16m-6-6 6 6-6 6" />,
    clock: <><circle cx="12" cy="12" r="9" /><path d="M12 7v6h4" /></>,
  };
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[type]}</svg>;
}
const models = [
  ['General', 'Base SmolLM2 model'],
  ['Books', 'Trained on book text'],
  ['Science', 'Trained on scientific abstracts'],
];
function App() {
  const [mode, setMode] = useState('Compress');
  const [model, setModel] = useState('Books');
  const [file, setFile] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [message, setMessage] = useState('');
  const [job, setJob] = useState(null);
  const [submitting, setSubmitting] = useState(false);
  const busy = submitting || job?.status === 'queued' || job?.status === 'running';
  useEffect(() => {
    if (!job?.id || !['queued', 'running'].includes(job.status)) return;
    const controller = new AbortController();
    let timer;
    async function poll() {
      try {
        const response = await fetch(`/api/jobs/${job.id}`, { signal: controller.signal });
        const next = await response.json();
        if (response.status === 404) {
          if (!controller.signal.aborted) {
            setJob({ ...job, status: 'failed', error: next.error });
            setMessage(next.error);
          }
          return;
        }
        if (!response.ok) throw new Error(next.error || 'Could not check processing status.');
        if (controller.signal.aborted) return;
        setJob(next);
        setMessage(next.status === 'failed' ? next.error : '');
        if (['queued', 'running'].includes(next.status)) timer = setTimeout(poll, 1500);
      } catch (error) {
        if (error.name !== 'AbortError') {
          if (controller.signal.aborted) return;
          setMessage('Connection interrupted. Retrying job status; keep the local server running.');
          timer = setTimeout(poll, 3000);
        }
      }
    }
    poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [job?.id, job?.status]);
  async function processFile() {
    if (!file || busy) return;
    setSubmitting(true);
    setJob(null);
    setMessage('');
    try {
      const query = new URLSearchParams({ operation: mode.toLowerCase(),
        model: { General: 'baseline', Books: 'fiction', Science: 'science' }[model], filename: file.name });
      const response = await fetch(`/api/jobs?${query}`, {
        method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: file,
      });
      const next = await response.json();
      if (!response.ok) throw new Error(next.error || 'Could not start processing.');
      setJob(next);
    } catch (error) {
      setMessage(error instanceof TypeError
        ? 'Cannot reach the local codec. Start the Python server and open http://127.0.0.1:8000.'
        : error.message);
    } finally { setSubmitting(false); }
  }
  const input = useRef(null);
  const helpDialog = useRef(null);
  const compress = mode === 'Compress';
  function selectFile(files) {
    const selected = files?.[0];
    if (!selected || busy) return;
    if (!selected.name.toLowerCase().endsWith(compress ? '.txt' : '.leek')) {
      setMessage(compress ? 'Choose a UTF-8 .txt file.' : 'Choose a .leek archive.');
      return;
    }
    const limit = compress ? 65536 : 2097152;
    if (selected.size > limit) {
      setMessage(compress ? 'Choose a text file up to 64 KiB for this local demo.' : 'Choose an archive up to 2 MiB.');
      return;
    }
    setJob(null);
    setFile(selected);
    setMessage('');
  }
  function changeMode(next) { if (busy) return; setJob(null); setMode(next); setFile(null); setMessage(''); }
  return <div className="site">
    <header className="header">
      <div className="identity"><a className="brand" href="./" aria-label="textleek home"><img src="/favicon.png" alt="" /><span>text<span className="brand-accent">leek</span></span></a><span className="experimental">Experimental</span></div>
      <button className="how-link" onClick={() => helpDialog.current.showModal()}>How it works</button>
    </header>
    <main>
      <div className="intro"><h1>Language models. Smaller text.</h1><p>Compress UTF-8 text and recover the original bytes exactly.</p></div>
      <section className="workspace" aria-label="Text compression workspace">
        <div className="tabs" role="tablist" aria-label="Operation">{['Compress', 'Decompress'].map(tab => <button key={tab} disabled={busy} id={`tab-${tab}`} role="tab" aria-selected={mode === tab} aria-controls="workspace-panel" tabIndex={mode === tab ? 0 : -1} onKeyDown={e => { if (['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) { e.preventDefault(); const next = e.key === 'Home' ? 'Compress' : e.key === 'End' ? 'Decompress' : mode === 'Compress' ? 'Decompress' : 'Compress'; changeMode(next); document.getElementById(`tab-${next}`).focus(); } }} onClick={() => changeMode(tab)}><Icon type={tab === 'Compress' ? 'upload' : 'archive'} />{tab}</button>)}</div>
        <div id="workspace-panel" role="tabpanel" aria-labelledby={`tab-${mode}`}>
          <div className="columns">
            <section className="input-section" aria-labelledby="input-heading">
              <div className="section-heading"><h2 id="input-heading">{compress ? 'Input text' : 'Input archive'}</h2><span className="format-badge">{compress ? '.txt · UTF-8' : '.leek'}</span></div>
              <input ref={input} type="file" accept={compress ? '.txt' : '.leek'} hidden onChange={e => { selectFile(e.target.files); e.target.value = ''; }} />
              <button disabled={busy} className={`dropzone${dragging ? ' dragging' : ''}`} onClick={() => input.current.click()} onDragOver={e => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={e => { e.preventDefault(); setDragging(false); selectFile(e.dataTransfer.files); }}><span className="upload-icon"><Icon type="upload" size={27} /></span><strong>{compress ? 'Drop a text file here' : 'Drop a .leek archive here'}</strong><span className="browse">Browse files</span><small>{compress ? 'UTF-8 .txt files only' : 'Experimental .leek archives only'}</small></button>
              {file ? <div className="file-row"><span className="file-icon"><Icon type="file" size={24} /></span><span className="file-details"><strong>{file.name}</strong><span>{(file.size / 1024).toFixed(1)} KB</span></span><button className="remove" disabled={busy} aria-label={`Remove ${file.name}`} onClick={() => { setJob(null); setFile(null); setMessage(''); }}><Icon type="close" size={18} /></button></div> : <div className="empty-file"><Icon type="file" size={17} /><span>{compress ? 'One text file at a time. Choose a file to begin.' : 'Choose an archive; its matching model is detected automatically.'}</span></div>}
            </section>
            <section className="model-section" aria-labelledby="model-heading"><h2 id="model-heading">Prediction model</h2>{compress ? <><div className="model-options">{models.map(([name, description]) => <label className={`model-option${model === name ? ' selected' : ''}`} key={name}><input type="radio" name="prediction-model" value={name} checked={model === name} disabled={busy} onChange={() => { setModel(name); setJob(null); setMessage(''); }} /><span><strong>{name}</strong><small>{description}</small></span></label>)}</div><p className="model-hint">The best model depends on your text.</p></> : <p className="model-hint">The archive identifies its model. textleek restores it with the matching local checkpoint and checks the recovered bytes.</p>}</section>
          </div>
          <div className="workspace-bottom">
            <aside className="processing-note"><Icon type="clock" size={23} /><div><strong>Processing can take several minutes</strong><p>Runs on this computer. Text limit: 64 KiB and 16,384 tokens. Archive upload limit: 2 MiB.</p></div></aside>
            <div className="action-row"><span className="output"><strong>Output:</strong> {compress ? '.leek archive' : 'original .txt file'}</span><button className="primary" disabled={!file || busy} onClick={processFile}>{busy ? 'Processing...' : compress ? 'Compress text' : 'Decompress text'}<Icon type="arrow" size={21} /></button></div>
            {busy && <section className="loading-panel" aria-labelledby="loading-title" aria-live="polite"><div className="loading-art" aria-hidden="true"><img className="loading-animation" src={loadingGif} alt="" /><img className="loading-still" src="/favicon.png" alt="" /></div><div className="loading-body"><div className="loading-heading"><h3 id="loading-title">A little less weight, in the making.</h3><span className="preview-badge">{job?.status === 'queued' ? 'Queued' : 'Processing'}</span></div><p className="loading-detail">{file?.name}</p><div className="loading-track" role="progressbar" aria-label="File processing in progress" aria-describedby="processing-stage"><span /></div><p className="loading-disclaimer" id="processing-stage">{submitting ? 'Uploading to your local codec...' : job?.stage}. Keep this page and the Python server open.</p></div></section>}
            {job?.status === 'completed' && <section className="result-panel" aria-live="polite"><h3>Exact recovery verified</h3><p>{job.download_name} is ready. Model: {{ baseline: 'General', fiction: 'Books', science: 'Science' }[job.model]}.</p><dl className="result-metrics"><div><dt>Original</dt><dd>{job.metrics.original_bytes.toLocaleString()} bytes</dd></div><div><dt>Archive</dt><dd>{job.metrics.archive_bytes.toLocaleString()} bytes</dd></div>{job.metrics.saving_percent != null && <div><dt>Space saved</dt><dd>{job.metrics.saving_percent.toFixed(2)}%</dd></div>}<div><dt>Processing</dt><dd>{job.metrics.processing_seconds.toFixed(1)} seconds</dd></div></dl>{job.metrics.saving_percent < 0 && <p>For this input, archive metadata and coding costs exceed the space saved.</p>}<a className="primary download-link" href={`/api/jobs/${job.id}/download`} download={job.download_name}>Download {compress ? '.leek archive' : 'restored text'}<Icon type="arrow" size={20} /></a><p className="retention-note">Download now. Results are held in local server memory for up to one hour, may be evicted after newer jobs, and are cleared when the server stops.</p></section>}
            {message && <p className="status" role="status">{message}</p>}
          </div>
        </div>
      </section>
      <aside className="compatibility"><span className="archive-icon"><Icon type="archive" size={25} /></span><div><h2>Keep the matching model available</h2><p>Restoring a .leek archive requires the same model and a compatible runtime.</p></div></aside>
      <footer><details id="about"><summary>About this experiment</summary><p>textleek explores lossless text compression using language model predictions and arithmetic coding. Exact recovery requires the matching model and a compatible codec runtime. This local app runs the codec on your computer and verifies recovery before offering an archive download.</p></details><span>Exact byte recovery <span className="separator">·</span> Experimental archive format</span></footer>
    </main>
    <dialog className="help-dialog" ref={helpDialog} aria-labelledby="help-title" aria-describedby="help-context" onClick={e => { if (e.target === e.currentTarget) { const rect = e.currentTarget.getBoundingClientRect(); if (e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom) e.currentTarget.close(); } }}>
      <div className="help-heading"><h2 id="help-title">How textleek works</h2><button className="remove" aria-label="Close explanation" onClick={() => helpDialog.current.close()}><Icon type="close" /></button></div>
      <ol className="help-steps">
        <li><h3>Choose your text</h3><p>Upload a UTF-8 <code>.txt</code> file and select General, Books, or Science.</p></li>
        <li><h3>Compress with a language model</h3><p>The model predicts the next piece of text. Arithmetic coding uses those predictions to represent predictable text with fewer bits.</p></li>
        <li><h3>Download your <code>.leek</code> file</h3><p>Compression can take several minutes. Savings depend on your text; very small files may get larger.</p></li>
        <li><h3>Restore the original</h3><p>Upload your <code>.leek</code> file under Decompress to recover the original bytes exactly. Restoration requires the matching model and compatible runtime.</p></li>
      </ol>
      <p className="help-context" id="help-context">Files are sent only to the Python server on this computer. Jobs are processed one at a time. Temporary inputs and results are held in server memory, not written as upload files. Completed results expire after one hour or may be evicted after newer jobs; stopping the server clears them. Download results before closing the page.</p>
      <div className="help-actions"><a href="./technical-details.html" target="_blank" rel="noopener noreferrer">Technical details <span aria-hidden="true">↗</span><span className="sr-only"> (opens in a new tab)</span></a><button className="primary" autoFocus onClick={() => helpDialog.current.close()}>Got it</button></div>
    </dialog>
  </div>;
}
createRoot(document.getElementById('root')).render(<App />);
