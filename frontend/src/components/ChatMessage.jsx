import ReactMarkdown from 'react-markdown';
import { downloadDocxFile } from '../services/api';
import { formatQualityLine } from '../utils/reportMessage';
import styles from './ChatMessage.module.css';

const CITATION_SPLIT = /(\(chunk_id=[^\s]+\s+page=[^)]+\))/g;
const CITATION_MATCH = /^\(chunk_id=[^\s]+\s+page=[^)]+\)$/;

function formatTime(ts) {
  if (!ts) return '';
  const diff = Date.now() - ts;
  const mins = Math.floor(diff / 60000);
  if (mins < 1) return 'Just now';
  if (mins < 60) return `${mins} min ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs} hr ago`;
  return new Date(ts).toLocaleDateString();
}

function renderWithCitations(content) {
  if (!content || !content.includes('chunk_id=')) {
    return <ReactMarkdown>{content}</ReactMarkdown>;
  }

  const parts = content.split(CITATION_SPLIT);

  return (
    <p className={styles.citationParagraph}>
      {parts.map((part, i) => {
        if (CITATION_MATCH.test(part)) {
          return (
            <span key={i} className={styles.citation}>
              {part}
            </span>
          );
        }
        if (!part) return null;
        return <span key={i}>{part}</span>;
      })}
    </p>
  );
}

function PipelineStats({ message }) {
  const coverageParts = [];
  if (message.pages != null) coverageParts.push(`${message.pages} pages`);
  if (message.chunks != null) coverageParts.push(`${message.chunks} sections indexed`);
  const quality = formatQualityLine(message);

  if (!coverageParts.length && !quality && !message.pipelineStats) return null;

  return (
    <div className={styles.statsBar}>
      {(message.pipelineStats || coverageParts.length > 0) && (
        <span className={styles.statsChip}>
          📑 {message.pipelineStats || coverageParts.join(' · ')}
        </span>
      )}
      {quality && <span className={styles.statsChip}>✓ {quality}</span>}
    </div>
  );
}

function ClassificationBadge({ classification }) {
  if (!classification) return null;
  const isHealthcare = classification.is_healthcare_related === true;
  const confidence = Math.round((classification.confidence ?? 0) * 100);
  return (
    <div className={styles.classificationBadge}>
      {isHealthcare ? 'Healthcare document' : 'Non-healthcare document'}
      {confidence > 0 && ` · ${confidence}% confidence`}
    </div>
  );
}

function DownloadLinks({ docxFile, label }) {
  if (!docxFile?.content_base64) return null;
  return (
    <div className={styles.downloads}>
      {label && <p className={styles.downloadLabel}>{label}</p>}
      <button
        type="button"
        className={styles.btn}
        onClick={() => downloadDocxFile(docxFile)}
      >
        Download Word Report
      </button>
    </div>
  );
}

function renderContent(message) {
  const { variant, filenames } = message;

  if (variant === 'welcome') {
    return (
      <>
        <span className={styles.iconPrefix}>✦</span>
        <ReactMarkdown>{message.content}</ReactMarkdown>
      </>
    );
  }

  if (variant === 'rejected') {
    return (
      <>
        <span className={styles.iconPrefix}>⛔</span>
        <p className={styles.statusLine}>Document not processed</p>
        <ClassificationBadge classification={message.classification} />
        {renderWithCitations(message.content)}
      </>
    );
  }

  if (variant === 'fileReady' && filenames?.length) {
    return (
      <>
        <span className={styles.iconPrefix}>✅</span>
        <p className={styles.statusLine}>
          {filenames.length > 1
            ? `${filenames.length} files processed — separate report per PDF`
            : 'BluHealth report ready'}
        </p>
        <div className={styles.chipRow}>
          {filenames.map((f) => (
            <span key={f} className={styles.filenameChip}>{f}</span>
          ))}
        </div>
        <PipelineStats message={message} />
        {renderWithCitations(message.content)}
      </>
    );
  }

  if (variant === 'documentChat') {
    return (
      <>
        <span className={styles.docChatBadge}>Document Q&amp;A</span>
        {renderWithCitations(message.content)}
      </>
    );
  }

  return renderWithCitations(message.content);
}

export default function ChatMessage({ message }) {
  const isUser = message.role === 'user';
  const variantClass = message.variant ? styles[message.variant] : '';
  const hasMultipleReports = message.reports?.length > 1;

  return (
    <div
      className={`${styles.row} ${isUser ? styles.userRow : styles.botRow} ${variantClass}`}
      style={{ animation: 'fadeSlideUp 0.3s ease' }}
    >
      {!isUser && (
        <div className={styles.avatarBot}>BH</div>
      )}

      <div className={`${styles.bubble} ${isUser ? styles.userBubble : styles.botBubble}`}>
        <div className={styles.content}>
          {renderContent(message)}
        </div>

        {hasMultipleReports ? (
          message.reports.map((report) => (
            <DownloadLinks
              key={report.job_id || report.filename}
              docxFile={report.docx_file}
              label={report.filename}
            />
          ))
        ) : (
          <DownloadLinks docxFile={message.docx_file} />
        )}

        <span className={styles.timestamp}>{formatTime(message.timestamp)}</span>
      </div>

      {isUser && (
        <div className={styles.avatarUser}>You</div>
      )}
    </div>
  );
}
