import { useEffect, useRef, useState } from 'react';
import Header from '../components/Header';
import Sidebar from '../components/Sidebar';
import ChatMessage from '../components/ChatMessage';
import ChatInput from '../components/ChatInput';
import { checkHealth, sendChat, uploadFile } from '../services/api';
import { buildChatMessage } from '../utils/reportMessage';
import styles from './ChatPage.module.css';

const WELCOME = {
  role: 'assistant',
  variant: 'welcome',
  content:
    'Welcome to **BluHealth** — the **Medical Review Report Converter**.\n\n' +
    'Upload a medical PDF to **extract the full document** (every page is indexed), run **healthcare classification**, ' +
    'extract all clinical facts, and generate a structured **BluHealth Medical Review Report** as a Word document.\n\n' +
    'After upload, ask questions about your document or request report details.',
  timestamp: Date.now(),
};

function withTimestamp(msg) {
  return { ...msg, timestamp: msg.timestamp || Date.now() };
}

export default function ChatPage() {
  const [ready, setReady] = useState(false);
  const [messages, setMessages] = useState([WELCOME]);
  const [busy, setBusy] = useState(false);
  const [statusText, setStatusText] = useState('');
  const [error, setError] = useState(null);
  const [uploadedFiles, setUploadedFiles] = useState([]);
  const [apiStatus, setApiStatus] = useState(null);
  const bottomRef = useRef(null);
  const initRef = useRef(false);

  const connectBackend = async () => {
    setError(null);
    try {
      const health = await checkHealth();
      setApiStatus(health);
      setReady(true);
    } catch {
        setError(
        'Could not connect to backend. Start the API server first (see README), then click Retry.',
      );
      setApiStatus(null);
      setReady(false);
    }
  };

  const handleNewReport = () => {
    setMessages([{ ...WELCOME, timestamp: Date.now() }]);
    setUploadedFiles([]);
    setError(null);
    setBusy(false);
    setStatusText('');
  };

  useEffect(() => {
    if (initRef.current) return;
    initRef.current = true;
    connectBackend();
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, busy, statusText]);

  const handleUpload = async (files) => {
    if (!ready || !files.length) return;

    const file = files[0];
    if (files.length > 1) {
      setMessages((m) => [
        ...m,
        withTimestamp({
          role: 'assistant',
          content: 'Please upload **one PDF at a time**.',
        }),
      ]);
      return;
    }

    setMessages((m) => [
      ...m,
      withTimestamp({ role: 'user', content: `Uploaded: **${file.name}**` }),
    ]);
    setBusy(true);
    setStatusText('Processing document…');
    setError(null);

    try {
      const result = await uploadFile(file);
      setUploadedFiles(result.uploaded || [file.name]);
      setMessages((m) => [
        ...m,
        withTimestamp({
          role: 'assistant',
          variant: 'fileReady',
          filenames: result.uploaded,
          content:
            `**Report ready.** Your Word document **${result.filename}** has been downloaded.\n\n` +
            'You can ask questions about this document in the chat.',
        }),
      ]);
    } catch (err) {
      if (err.message?.includes('Failed to fetch') || err.message?.includes('Network')) {
        setError(
          'Could not reach the backend. Ensure uvicorn is running on port 8004, then click Retry.',
        );
        setMessages((m) => [
          ...m,
          withTimestamp({
            role: 'assistant',
            content:
              '**Connection error:** Could not reach the API server. Start the backend with `python main.py` in the `backend` folder, then retry.',
          }),
        ]);
      } else {
        setError(err.message);
        setMessages((m) => [
          ...m,
          withTimestamp({ role: 'assistant', content: `**Error:** ${err.message}` }),
        ]);
      }
    } finally {
      setBusy(false);
      setStatusText('');
    }
  };

  const handleRemoveFile = (name) => {
    setUploadedFiles((f) => f.filter((x) => x !== name));
  };

  const handleSend = async (text) => {
    if (!ready || !text.trim()) return;

    setMessages((m) => [...m, withTimestamp({ role: 'user', content: text })]);
    setBusy(true);
    setError(null);
    setStatusText('Analyzing your question…');

    try {
      const response = await sendChat(text, 'chat');
      setMessages((m) => [...m, withTimestamp(buildChatMessage(response))]);
    } catch (err) {
      let detail = typeof err.message === 'string' ? err.message : 'Request failed';
      if (detail.includes('OPENAI_API_KEY')) {
        detail = 'Chat is unavailable because OPENAI_API_KEY is not configured on the server.';
      }
      setMessages((m) => [
        ...m,
        withTimestamp({ role: 'assistant', content: detail }),
      ]);
    } finally {
      setBusy(false);
      setStatusText('');
    }
  };

  return (
    <div className={styles.app}>
      <Sidebar
        recentFiles={uploadedFiles}
        onNewReport={handleNewReport}
        disabled={busy}
      />

      <div className={styles.main}>
        <Header apiStatus={apiStatus} />

        <div className={styles.chatArea}>
          <main className={styles.chat}>
            <div className={styles.chatInner}>
              {messages.map((msg, i) => (
                <ChatMessage key={i} message={msg} />
              ))}

              {busy && (
                <div className={styles.loadingCard}>
                  <div className={styles.loadingDots}>
                    <span className={styles.dot} />
                    <span className={styles.dot} />
                    <span className={styles.dot} />
                  </div>
                  <p className={styles.loadingText}>
                    ⚙ {statusText || 'Processing…'}
                  </p>
                </div>
              )}

              {error && (
                <div className={styles.errorBanner}>
                  <span>{error}</span>
                  <button type="button" className={styles.retryBtn} onClick={() => connectBackend()}>
                    Retry
                  </button>
                </div>
              )}
              <div ref={bottomRef} />
            </div>
          </main>
        </div>

        <ChatInput
          onSend={handleSend}
          onUpload={handleUpload}
          onRemoveFile={handleRemoveFile}
          disabled={!ready || busy}
          files={uploadedFiles}
        />
      </div>
    </div>
  );
}
