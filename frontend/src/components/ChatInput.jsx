import { useRef } from 'react';
import styles from './ChatInput.module.css';

export default function ChatInput({
  onSend,
  onUpload,
  onRemoveFile,
  disabled,
  files,
}) {
  const inputRef = useRef(null);
  const fileRef = useRef(null);

  const handleSubmit = (e) => {
    e.preventDefault();
    const text = inputRef.current?.value?.trim();
    if (!text || disabled) return;
    onSend(text);
    inputRef.current.value = '';
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  const handleFileChange = (e) => {
    const selected = Array.from(e.target.files || []);
    if (selected.length) onUpload(selected);
    e.target.value = '';
  };

  return (
    <div className={styles.wrapper}>
      <div className={styles.inner}>
        {files?.length > 0 && (
          <div className={styles.toolbar}>
            {files?.map((f) => (
              <span key={f} className={styles.chip}>
                <span className={styles.chipIcon}>📄</span>
                <span className={styles.chipName}>{f}</span>
                {onRemoveFile && (
                  <button
                    type="button"
                    className={styles.chipDismiss}
                    onClick={() => onRemoveFile(f)}
                    disabled={disabled}
                    aria-label="Remove file"
                  >
                    ✕
                  </button>
                )}
              </span>
            ))}
          </div>
        )}

        <form className={styles.form} onSubmit={handleSubmit}>
          <button
            type="button"
            className={styles.attachBtn}
            onClick={() => fileRef.current?.click()}
            disabled={disabled}
            title="Upload PDF"
          >
            📎
          </button>
          <input
            ref={fileRef}
            type="file"
            accept=".pdf"
            multiple
            hidden
            onChange={handleFileChange}
          />
          <div className={styles.inputWrap}>
            <textarea
              ref={inputRef}
              className={styles.input}
              placeholder="Ask about your uploaded PDF or platform capabilities..."
              rows={1}
              disabled={disabled}
              onKeyDown={handleKeyDown}
            />
            <button type="submit" className={styles.sendBtn} disabled={disabled}>
              ↑
            </button>
          </div>
        </form>

        <p className={styles.hint}>
          Upload PDFs for full-document analysis · Chat uses indexed document sections after upload
        </p>
      </div>
    </div>
  );
}
